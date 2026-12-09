// src/ui/widgets.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Terminal `UI` widgets: eighth-block bars, sparklines, braille graphs and heat strips.

use ratatui::style::{Color, Modifier, Style};

use crate::ui::palette::{
    ColorDepth, ColorScheme, MetricHue, Palette, Tone, bar_color, clamp_unit, graph_row_color,
    heat_cell_color,
};
use crate::ui::text::{CellLine, CellSpan, exact_span, merge_adjacent};

const EIGHTH_BLOCKS: [char; 7] = ['▏', '▎', '▍', '▌', '▋', '▊', '▉'];
const SPARK_BLOCKS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
const BRAILLE_BASE: u32 = 0x2800;
const BRAILLE_LEFT: [u32; 4] = [0x01, 0x02, 0x04, 0x40];
const BRAILLE_RIGHT: [u32; 4] = [0x08, 0x10, 0x20, 0x80];

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn round_units(fraction: f32, scale: usize) -> usize {
    let v = clamp_unit(fraction);
    ((f64::from(v) * (scale as f64)).round() as usize).min(scale)
}

#[expect(clippy::cast_precision_loss)]
fn row_level(row: usize, height: usize) -> f32 {
    ((height - row) as f32) / (height as f32)
}

/// One metric series plotted inside a [`graph_stack`].
#[derive(Clone, Debug)]
pub struct GraphSeries<'a> {
    /// Series label shown on the first row when `label_width > 0`.
    pub name: &'a str,
    /// Normalized historical samples (`0.0..=1.0`).
    pub values: &'a [f32],
    /// Metric hue used when coloring the braille rows.
    pub hue: MetricHue,
    /// Current formatted readout shown in bold on the second row.
    pub readout: &'a str,
}

impl<'a> GraphSeries<'a> {
    /// Constructs a [`GraphSeries`] from its name, sample slice, hue and current readout.
    #[must_use]
    pub const fn new(name: &'a str, values: &'a [f32], hue: MetricHue, readout: &'a str) -> Self {
        Self {
            name,
            values,
            hue,
            readout,
        }
    }
}

/// Renders a horizontal progress bar of `width` cells using eighth-block partials
/// (`'▏'`..`'▉'` and `'█'`) over `track_bg`.
#[must_use]
pub fn horizontal_bar(value: f32, width: usize, fg: Color, track_bg: Color) -> CellSpan {
    let style = Style::default().fg(fg).bg(track_bg);
    if width == 0 {
        return CellSpan::new(String::new(), style);
    }
    let total_eighths = round_units(value, width.saturating_mul(8));
    let full = total_eighths / 8;
    let rem = total_eighths % 8;

    let mut text = String::with_capacity(width * 3);
    for _ in 0..full {
        text.push('█');
    }
    let used = if rem > 0 {
        text.push(EIGHTH_BLOCKS[rem - 1]);
        full + 1
    } else {
        full
    };
    for _ in 0..(width - used) {
        text.push(' ');
    }
    CellSpan::new(text, style)
}

/// Renders a horizontal bar colored with [`bar_color`] over the palette track.
#[must_use]
pub fn styled_bar(
    value: f32,
    width: usize,
    scheme: ColorScheme,
    depth: ColorDepth,
    hue: MetricHue,
    state_tone: Tone,
) -> CellSpan {
    let fg = bar_color(scheme, depth, hue, value, state_tone);
    let track = Palette::new(depth).track;
    horizontal_bar(value, width, fg, track)
}

/// Renders a single-row sparkline (`' '`..`'█'`) over the last `width` samples,
/// left-padding missing history with `0.0`.
#[must_use]
pub fn sparkline(
    values: &[f32],
    width: usize,
    scheme: ColorScheme,
    depth: ColorDepth,
    hue: MetricHue,
) -> CellLine {
    if width == 0 {
        return CellLine::default();
    }
    let pad = width.saturating_sub(values.len());
    let tail = &values[values.len().saturating_sub(width)..];
    let mut spans = Vec::with_capacity(width);
    for sample in std::iter::repeat_n(0.0_f32, pad).chain(tail.iter().copied()) {
        let idx = round_units(sample, 8);
        let fg = bar_color(scheme, depth, hue, sample, Tone::Text);
        spans.push(CellSpan::new(
            SPARK_BLOCKS[idx].to_string(),
            Style::default().fg(fg),
        ));
    }
    merge_adjacent(CellLine::new(spans))
}

/// Encodes `values` into `height` rows of `width` braille characters (`2` samples per cell
/// horizontally, `4` dots per cell vertically).
///
/// Values above `0.005` light at least one dot so low non-zero activity stays visible.
#[must_use]
pub fn braille_rows(values: &[f32], width: usize, height: usize) -> Vec<String> {
    if height == 0 {
        return Vec::new();
    }
    if width == 0 {
        return vec![String::new(); height];
    }

    let sample_count = width * 2;
    let total_dots = height * 4;
    let pad = sample_count.saturating_sub(values.len());
    let tail = &values[values.len().saturating_sub(sample_count)..];

    let mut dot_heights = Vec::with_capacity(sample_count);
    dot_heights.extend(std::iter::repeat_n(0_usize, pad));
    for &raw in tail {
        let x = clamp_unit(raw);
        let filled = if x > 0.005 {
            round_units(x, total_dots).max(1)
        } else {
            0
        };
        dot_heights.push(filled);
    }

    let mut rows = Vec::with_capacity(height);
    for r in 0..height {
        let base_dot = (height - 1 - r) * 4;
        let mut row_text = String::with_capacity(width * 3);
        for c in 0..width {
            let left_h = dot_heights[c * 2];
            let right_h = dot_heights[c * 2 + 1];
            let mut mask = 0_u32;
            for d in 0..4 {
                let dot_y = base_dot + (3 - d);
                if dot_y < left_h {
                    mask |= BRAILLE_LEFT[d];
                }
                if dot_y < right_h {
                    mask |= BRAILLE_RIGHT[d];
                }
            }
            let ch = char::from_u32(BRAILLE_BASE | mask).unwrap_or('⠀');
            row_text.push(ch);
        }
        rows.push(row_text);
    }
    rows
}

/// Renders a multi-row braille graph colored row-by-row with [`graph_row_color`].
#[must_use]
pub fn braille_graph(
    values: &[f32],
    width: usize,
    height: usize,
    scheme: ColorScheme,
    depth: ColorDepth,
    hue: MetricHue,
) -> Vec<CellLine> {
    if height == 0 {
        return Vec::new();
    }
    if width == 0 {
        return vec![CellLine::default(); height];
    }
    braille_rows(values, width, height)
        .into_iter()
        .enumerate()
        .map(|(r, text)| {
            let fg = graph_row_color(scheme, depth, hue, row_level(r, height));
            CellLine::new(vec![CellSpan::new(text, Style::default().fg(fg))])
        })
        .collect()
}

/// Splits `rows` across `clamp(rows / 4, 1, series.len())` stacked braille graphs,
/// prepending an optional left label gutter of `label_width` cells.
///
/// When `label_width > 0`, each graph shows its `name` on row `0`, its bold `readout`
/// on row `1`, and (on the top graph when `label_width >= 15`) `" last X.Y min"` on row `2`.
#[must_use]
pub fn graph_stack(
    series: &[GraphSeries<'_>],
    graph_width: usize,
    rows: usize,
    label_width: usize,
    scheme: ColorScheme,
    depth: ColorDepth,
) -> Vec<CellLine> {
    if rows == 0 {
        return Vec::new();
    }
    if series.is_empty() {
        return vec![CellLine::blank(label_width + graph_width); rows];
    }

    let count = (rows / 4).clamp(1, series.len());
    let base_h = rows / count;
    let extra = rows - base_h * count;

    let pal = Palette::new(depth);
    let text_style = Style::default().fg(pal.text);
    let bright_bold = Style::default().fg(pal.bright).add_modifier(Modifier::BOLD);
    let dim_style = Style::default().fg(pal.dim);

    let mut out = Vec::with_capacity(rows);
    for (idx, item) in series.iter().take(count).enumerate() {
        let h = if idx == 0 { base_h + extra } else { base_h };
        let graph_lines = braille_graph(item.values, graph_width, h, scheme, depth, item.hue);
        for (r, g_line) in graph_lines.into_iter().enumerate() {
            if label_width == 0 {
                out.push(g_line);
                continue;
            }
            let label = match r {
                0 => exact_span(&format!(" {}", item.name), label_width, text_style),
                1 => exact_span(&format!(" {}", item.readout), label_width, bright_bold),
                2 if idx == 0 && label_width >= 15 => {
                    let tenths = (graph_width * 2 + 3) / 6;
                    let span_txt = format!(" last {}.{} min", tenths / 10, tenths % 10);
                    exact_span(&span_txt, label_width, dim_style)
                }
                _ => CellSpan::blank(label_width),
            };
            let mut spans = Vec::with_capacity(1 + g_line.spans.len());
            spans.push(label);
            spans.extend(g_line.spans);
            out.push(CellLine::new(spans));
        }
    }
    out
}

/// Renders a vertical bar column of `height` characters from top row `0` to bottom row `height - 1`.
#[must_use]
pub fn vertical_bar_column(value: f32, height: usize) -> Vec<char> {
    if height == 0 {
        return Vec::new();
    }
    let total_eighths = round_units(value, height.saturating_mul(8));
    (0..height)
        .map(|screen_row| {
            let from_bottom = height - 1 - screen_row;
            let row_eighths = total_eighths.saturating_sub(from_bottom * 8).min(8);
            SPARK_BLOCKS[row_eighths]
        })
        .collect()
}

/// Downsamples `1 Hz` optional readings into `cols` two-sample averages (`1` column = `2 s`),
/// preserving `None` gaps.
///
/// Missing leading history is left-padded with `None`. Within each two-sample bucket,
/// two present readings are averaged, a single present reading is kept, and `(None, None)`
/// remains `None`.
#[must_use]
pub fn bucket_pairs(values: &[Option<f32>], cols: usize) -> Vec<Option<f32>> {
    if cols == 0 {
        return Vec::new();
    }
    let needed = cols * 2;
    let pad = needed.saturating_sub(values.len());
    let tail = &values[values.len().saturating_sub(needed)..];
    let mut iter = std::iter::repeat_n(None, pad).chain(tail.iter().copied());

    let mut out = Vec::with_capacity(cols);
    for _ in 0..cols {
        let first = iter.next().flatten();
        let second = iter.next().flatten();
        let avg = match (first, second) {
            (Some(a), Some(b)) => Some((a + b) * 0.5),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        out.push(avg);
    }
    out
}

/// Renders `buckets` as a [`CellLine`] of `'█'` heat-strip cells colored by
/// [`heat_cell_color`] (with `None` rendered in the palette `track` color).
#[must_use]
pub fn heat_strip_spans(
    buckets: &[Option<f32>],
    scheme: ColorScheme,
    depth: ColorDepth,
    hue: MetricHue,
) -> CellLine {
    let track = Palette::new(depth).track;
    let spans = buckets
        .iter()
        .map(|entry| {
            let fg = entry.map_or(track, |v| heat_cell_color(scheme, depth, hue, v));
            CellSpan::new("█", Style::default().fg(fg))
        })
        .collect();
    merge_adjacent(CellLine::new(spans))
}

/// Builds a heat-strip time-axis row of `cols` cells with `"now"` flush right and
/// `"-60s"`, `"-120s"`, ... placed every `30` columns (`60 s` at `2 s` per column).
#[must_use]
pub fn time_axis_row(cols: usize, dim_style: Style) -> CellSpan {
    let mut buf = vec![b' '; cols];
    let mut step = 0_usize;
    while step * 30 < cols {
        let right_pos = cols - 1 - step * 30;
        let label = if step == 0 {
            "now".to_owned()
        } else {
            format!("-{}s", step * 60)
        };
        let bytes = label.as_bytes();
        if right_pos + 1 >= bytes.len() {
            let start = right_pos + 1 - bytes.len();
            buf[start..=right_pos].copy_from_slice(bytes);
        }
        step += 1;
    }
    let text = String::from_utf8(buf).unwrap_or_default();
    CellSpan::new(text, dim_style)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn horizontal_bar_renders_eighth_blocks_and_exact_width() {
        let pal = Palette::default();
        let zero = horizontal_bar(0.0, 4, pal.ok, pal.track);
        assert_eq!(zero.text, "    ");
        assert_eq!(zero.cell_width(), 4);
        assert_eq!(zero.style.bg, Some(pal.track));

        let full = horizontal_bar(1.0, 4, pal.bad, pal.track);
        assert_eq!(full.text, "████");
        assert_eq!(full.cell_width(), 4);

        // 1.5 cells out of 4 (value = 0.375 -> 12 eighths = 1 full + 4/8 '▌' + 2 spaces)
        let partial = horizontal_bar(0.375, 4, pal.warn, pal.track);
        assert_eq!(partial.text, "█▌  ");
        assert_eq!(partial.cell_width(), 4);

        // Step through every eighth on a 1-cell bar: ' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉', '█'.
        let expected = [" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█"];
        for (step, &want) in expected.iter().enumerate() {
            #[expect(clippy::cast_precision_loss)]
            let v = (step as f32) / 8.0;
            let bar = horizontal_bar(v, 1, pal.ok, pal.track);
            assert_eq!(bar.text, want);
            assert_eq!(bar.cell_width(), 1);
        }

        assert_eq!(horizontal_bar(0.5, 0, pal.ok, pal.track).cell_width(), 0);

        let sb = styled_bar(
            0.5,
            6,
            ColorScheme::Metric,
            ColorDepth::TrueColor,
            MetricHue::Sm,
            Tone::Ok,
        );
        assert_eq!(sb.cell_width(), 6);
        assert_eq!(sb.style.bg, Some(pal.track));
    }

    #[test]
    fn sparkline_pads_left_and_colors_values() {
        assert!(
            sparkline(
                &[0.5, 1.0],
                0,
                ColorScheme::Heat,
                ColorDepth::TrueColor,
                MetricHue::Sm
            )
            .is_empty()
        );

        let line = sparkline(
            &[0.0, 0.5, 1.0],
            5,
            ColorScheme::Heat,
            ColorDepth::TrueColor,
            MetricHue::Sm,
        );
        assert_eq!(line.cell_width(), 5);
        assert_eq!(line.plain_text(), "   ▄█");

        let ansi = sparkline(
            &[0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
            8,
            ColorScheme::Metric,
            ColorDepth::Ansi256,
            MetricHue::Tensor,
        );
        assert_eq!(ansi.cell_width(), 8);
        assert_eq!(ansi.plain_text(), "▁▂▃▄▅▆▇█");
    }

    #[test]
    fn braille_rows_match_bit_patterns_and_low_activity_floor() {
        assert!(braille_rows(&[0.5], 4, 0).is_empty());
        assert_eq!(braille_rows(&[0.5], 0, 2), vec!["", ""]);

        // 1x1 cell (2 samples, 4 vertical dots):
        // Left = 0.006 (> 0.005 -> 1 bottom dot = 0x40), Right = 0.0 (0 dots) -> U+2840 '⡀'.
        let low = braille_rows(&[0.006, 0.0], 1, 1);
        assert_eq!(low, vec!["⡀"]);

        // Below or equal to 0.005 stays blank U+2800 '⠀'.
        let idle = braille_rows(&[0.005, 0.0], 1, 1);
        assert_eq!(idle, vec!["⠀"]);

        // Left = 0.0, Right = 0.01 -> bottom-right dot 0x80 -> U+2880 '⢀'.
        let low_right = braille_rows(&[0.0, 0.01], 1, 1);
        assert_eq!(low_right, vec!["⢀"]);

        // Full 1.0 on both samples lights all 8 dots -> U+28FF '⣿'.
        let full = braille_rows(&[1.0, 1.0], 1, 2);
        assert_eq!(full, vec!["⣿", "⣿"]);

        // 2-row graph (total 8 dots): Left = 0.5 (4 dots -> bottom row full 0x47, top row 0),
        // Right = 1.0 (8 dots -> both rows full 0xB8).
        // Top row: 0x2800 | 0xB8 = U+28B8 '⢸'; Bottom row: 0x2800 | 0x47 | 0xB8 = U+28FF '⣿'.
        let half_and_full = braille_rows(&[0.5, 1.0], 1, 2);
        assert_eq!(half_and_full, vec!["⢸", "⣿"]);

        assert!(
            braille_graph(
                &[0.5],
                2,
                0,
                ColorScheme::Heat,
                ColorDepth::TrueColor,
                MetricHue::Sm
            )
            .is_empty()
        );

        let g = braille_graph(
            &[0.2, 0.8, 0.6, 1.0],
            2,
            3,
            ColorScheme::Heat,
            ColorDepth::TrueColor,
            MetricHue::Sm,
        );
        assert_eq!(g.len(), 3);
        for row in &g {
            assert_eq!(row.cell_width(), 2);
        }
        assert_eq!(
            braille_graph(
                &[0.5],
                0,
                2,
                ColorScheme::Heat,
                ColorDepth::TrueColor,
                MetricHue::Sm
            )
            .len(),
            2
        );
    }

    #[test]
    fn graph_stack_splits_by_four_rows_and_renders_labels() {
        let s1 = [0.8_f32; 20];
        let s2 = [0.6_f32; 20];
        let s3 = [0.4_f32; 20];
        let series = [
            GraphSeries::new("SM active", &s1, MetricHue::Sm, " 80%"),
            GraphSeries::new("Tensor", &s2, MetricHue::Tensor, " 60%"),
            GraphSeries::new("HBM bw", &s3, MetricHue::Dram, " 40%"),
        ];

        assert!(
            graph_stack(&series, 20, 0, 15, ColorScheme::Heat, ColorDepth::TrueColor).is_empty()
        );

        let empty_series = graph_stack(&[], 10, 3, 5, ColorScheme::Heat, ColorDepth::TrueColor);
        assert_eq!(empty_series.len(), 3);
        assert_eq!(empty_series[0].cell_width(), 15);

        // 5 rows -> clamp(5 / 4, 1, 3) = 1 graph, with label_width = 15 (>= 15 shows "last X.Y min").
        // graph_width = 90 -> 180 s = 3.0 min.
        let one = graph_stack(
            &series,
            90,
            5,
            15,
            ColorScheme::Metric,
            ColorDepth::TrueColor,
        );
        assert_eq!(one.len(), 5);
        for line in &one {
            assert_eq!(line.cell_width(), 105);
        }
        assert!(one[0].plain_text().starts_with(" SM active"));
        assert!(one[1].plain_text().starts_with("  80%"));
        assert!(one[1].spans[0].style.add_modifier.contains(Modifier::BOLD));
        assert!(one[2].plain_text().starts_with(" last 3.0 min"));

        // Narrow label_width (< 15) omits the "last X.Y min" line on row 2.
        let narrow_lab = graph_stack(&series, 30, 4, 10, ColorScheme::Heat, ColorDepth::TrueColor);
        assert_eq!(narrow_lab.len(), 4);
        assert!(!narrow_lab[2].plain_text().contains("last"));

        // 9 rows -> clamp(9 / 4, 1, 3) = 2 graphs of [5, 4] rows.
        let two = graph_stack(&series, 30, 9, 15, ColorScheme::State, ColorDepth::Ansi256);
        assert_eq!(two.len(), 9);
        assert!(two[0].plain_text().starts_with(" SM active"));
        assert!(two[5].plain_text().starts_with(" Tensor"));
        assert!(!two[7].plain_text().contains("last"));

        // 12 rows with label_width = 0 -> 3 graphs of [4, 4, 4] rows without labels.
        let three_nolab = graph_stack(&series, 20, 12, 0, ColorScheme::Heat, ColorDepth::TrueColor);
        assert_eq!(three_nolab.len(), 12);
        for line in &three_nolab {
            assert_eq!(line.cell_width(), 20);
        }
    }

    #[test]
    fn vertical_bar_column_fills_bottom_to_top() {
        assert!(vertical_bar_column(0.5, 0).is_empty());
        assert_eq!(vertical_bar_column(0.0, 3), vec![' ', ' ', ' ']);
        assert_eq!(vertical_bar_column(1.0, 3), vec!['█', '█', '█']);
        assert_eq!(vertical_bar_column(0.375, 4), vec![' ', ' ', '▄', '█']);
    }

    #[test]
    fn bucket_pairs_and_time_axis_row_preserve_gaps_and_ticks() {
        assert!(bucket_pairs(&[Some(0.5)], 0).is_empty());

        // Covers (None, None), (Some, Some), (Some, None) and (None, Some).
        let samples = [
            Some(0.2),
            Some(0.6),
            None,
            None,
            Some(0.5),
            None,
            None,
            Some(0.8),
        ];
        let buckets = bucket_pairs(&samples, 5);
        assert_eq!(buckets.len(), 5);
        assert_eq!(buckets[0], None);
        assert!((buckets[1].unwrap() - 0.4).abs() < 1e-6);
        assert_eq!(buckets[2], None);
        assert!((buckets[3].unwrap() - 0.5).abs() < 1e-6);
        assert!((buckets[4].unwrap() - 0.8).abs() < 1e-6);

        let strip = heat_strip_spans(
            &buckets,
            ColorScheme::Heat,
            ColorDepth::TrueColor,
            MetricHue::Sm,
        );
        assert_eq!(strip.cell_width(), 5);
        assert_eq!(strip.plain_text(), "█████");

        let dim = Style::default();
        assert_eq!(time_axis_row(0, dim).cell_width(), 0);
        assert_eq!(time_axis_row(2, dim).text, "  ");
        // At cols = 32, "-60s" at right_pos = 1 does not fit without clipping, so only "now" appears.
        let ax32 = time_axis_row(32, dim);
        assert_eq!(ax32.cell_width(), 32);
        assert!(ax32.text.ends_with("now"));
        assert!(!ax32.text.contains("60s"));

        let ax35 = time_axis_row(35, dim);
        assert_eq!(ax35.cell_width(), 35);
        assert!(ax35.text.ends_with("now"));
        assert_eq!(&ax35.text[1..5], "-60s");

        let ax66 = time_axis_row(66, dim);
        assert_eq!(ax66.cell_width(), 66);
        assert!(ax66.text.ends_with("now"));
        assert!(ax66.text.contains("-60s"));
        assert!(ax66.text.contains("-120s"));
    }
}
