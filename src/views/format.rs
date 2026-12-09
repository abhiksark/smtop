// src/views/format.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! High-contrast numeric cell builders, unit formatting, and hardware label shorteners.

use ratatui::style::Style;

use crate::layout::{
    LinksCellMode, MemoryCellMode, links_cell_mode, memory_cell_mode, metric_bar_width,
};
use crate::model::{HintTone, Ring, TimelineMetric};
use crate::snapshot::Reading;
use crate::ui::{
    CellSpan, ColorDepth, ColorScheme, MetricHue, Palette, Tone, cell_width, exact_span, pad_left,
    pad_right, styled_bar,
};

/// Bytes per gibibyte (`2^30`) as `f64`.
pub const GIB_F64: f64 = 1_073_741_824.0;

/// Bytes per mebibyte (`2^20`) as `f64`.
pub const MIB_F64: f64 = 1_048_576.0;

/// Rounds a `0.0..=1.0` `f32` fraction to an integer percentage (`0..=100`).
#[must_use]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn round_pct_f32(value: f32) -> u32 {
    if !value.is_finite() {
        return 0;
    }
    (value.clamp(0.0, 1.0) * 100.0).round() as u32
}

/// Rounds a `0.0..=1.0` `f64` fraction to an integer percentage (`0..=100`).
#[must_use]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn round_pct_f64(value: f64) -> u32 {
    if !value.is_finite() {
        return 0;
    }
    (value.clamp(0.0, 1.0) * 100.0).round() as u32
}

/// Maps a model [`HintTone`] to a `UI` [`Tone`].
#[must_use]
pub const fn hint_tone_to_ui(tone: HintTone) -> Tone {
    match tone {
        HintTone::Ok => Tone::Ok,
        HintTone::Warn => Tone::Warn,
        HintTone::Dim => Tone::Dim,
    }
}

/// Maps a [`TimelineMetric`] to its [`MetricHue`].
#[must_use]
pub const fn timeline_metric_hue(metric: TimelineMetric) -> MetricHue {
    match metric {
        TimelineMetric::SmActive => MetricHue::Sm,
        TimelineMetric::Tensor => MetricHue::Tensor,
        TimelineMetric::Hbm => MetricHue::Dram,
        TimelineMetric::Nvlink => MetricHue::Nvlink,
        TimelineMetric::Power => MetricHue::Power,
    }
}

/// Collects up to `count` recent samples from `ring`, mapping `None` and non-finite values to `0.0`.
#[must_use]
pub fn ring_tail_f32(ring: &Ring<Option<f32>>, count: usize) -> Vec<f32> {
    ring.iter_last(count)
        .map(|opt| match opt {
            Some(v) if v.is_finite() => v.clamp(0.0, 1.0),
            _ => 0.0,
        })
        .collect()
}

/// Renders a placeholder `"–"` cell of exact `width` display cells in `dim_style`.
#[must_use]
pub fn dash_cell(width: usize, dim_style: Style) -> Vec<CellSpan> {
    if width == 0 {
        return Vec::new();
    }
    if width <= 2 {
        return vec![exact_span("–", width, dim_style)];
    }
    let right_pad = if width >= 5 { 2 } else { 1 };
    let left_w = width - right_pad;
    let aligned = pad_right(&pad_left("–", left_w), width);
    vec![CellSpan::new(aligned, dim_style)]
}

/// Renders an overview utilization cell (`SM`, `Tensor`, `HBM`, or `NVLink`) of exact `width` cells
/// with primary digits and a dimmed `'%'` unit suffix.
#[must_use]
pub fn metric_ratio_cell(
    reading: Option<f32>,
    width: usize,
    scheme: ColorScheme,
    depth: ColorDepth,
    hue: MetricHue,
    pal: &Palette,
) -> Vec<CellSpan> {
    if width == 0 {
        return Vec::new();
    }
    let dim_style = Style::new().fg(pal.dim);
    let Some(val) = reading.filter(|v| v.is_finite()) else {
        return dash_cell(width, dim_style);
    };
    let text_style = Style::new().fg(pal.text);
    let pct = round_pct_f32(val);
    let digits = format!("{pct:>3}");

    if let Some(bar_w) = metric_bar_width(width) {
        let bar = styled_bar(val, bar_w, scheme, depth, hue, Tone::Text);
        return vec![
            bar,
            CellSpan::new(format!(" {digits}"), text_style),
            CellSpan::new("% ", dim_style),
        ];
    }
    if width >= 5 {
        let lead = width - 5;
        let mut spans = Vec::with_capacity(3);
        if lead > 0 {
            spans.push(CellSpan::blank(lead));
        }
        spans.push(CellSpan::new(digits, text_style));
        spans.push(CellSpan::new("% ", dim_style));
        return spans;
    }
    vec![exact_span(&format!("{pct}%"), width, text_style)]
}

/// Renders an overview framebuffer memory cell of exact `width` cells, coloring usage above `90%`
/// in `warn` and above `95%` in `bad` while dimming the `"/totalG"` or `'%'` unit suffix.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn memory_cell(
    used: Reading<u64>,
    total: Reading<u64>,
    width: usize,
    scheme: ColorScheme,
    depth: ColorDepth,
    pal: &Palette,
) -> Vec<CellSpan> {
    if width == 0 {
        return Vec::new();
    }
    let dim_style = Style::new().fg(pal.dim);
    let (Some(u), Some(t)) = (used.value(), total.value()) else {
        return dash_cell(width, dim_style);
    };
    if t == 0 {
        return dash_cell(width, dim_style);
    }

    let frac = ((u as f64) / (t as f64)).clamp(0.0, 1.0);
    let (tone, fg) = if frac > 0.95 {
        (Tone::Bad, pal.bad)
    } else if frac > 0.90 {
        (Tone::Warn, pal.warn)
    } else {
        (Tone::Text, pal.text)
    };
    let val_style = Style::new().fg(fg);

    let used_gib = ((u as f64) / GIB_F64).round() as u64;
    let total_gib = ((t as f64) / GIB_F64).round().max(1.0) as u64;
    let used_str = used_gib.to_string();
    let suffix_str = format!("/{total_gib}G");

    match memory_cell_mode(width) {
        MemoryCellMode::BarAndText { bar_width } => {
            let bar = styled_bar(
                frac as f32,
                bar_width,
                scheme,
                depth,
                MetricHue::Memory,
                tone,
            );
            let combined = used_str.len() + suffix_str.len();
            if combined <= 7 {
                let trailing = 8 - combined;
                vec![
                    bar,
                    CellSpan::new(format!(" {used_str}"), val_style),
                    CellSpan::new(format!("{suffix_str}{}", " ".repeat(trailing)), dim_style),
                ]
            } else if used_str.len() < 7 {
                let trailing = 8 - (used_str.len() + 1);
                vec![
                    bar,
                    CellSpan::new(format!(" {used_str}"), val_style),
                    CellSpan::new(format!("G{}", " ".repeat(trailing)), dim_style),
                ]
            } else {
                vec![
                    bar,
                    exact_span(&format!(" {used_str}G"), width - bar_width, val_style),
                ]
            }
        }
        MemoryCellMode::TextOnly => {
            let budget = width - 1;
            let combined = used_str.len() + suffix_str.len();
            if combined <= budget {
                let trailing = (width - combined).max(1);
                vec![
                    CellSpan::new(used_str, val_style),
                    CellSpan::new(format!("{suffix_str}{}", " ".repeat(trailing)), dim_style),
                ]
            } else if used_str.len() < budget {
                let trailing = width - (used_str.len() + 1);
                vec![
                    CellSpan::new(used_str, val_style),
                    CellSpan::new(format!("G{}", " ".repeat(trailing)), dim_style),
                ]
            } else {
                vec![exact_span(&format!("{used_str}G"), width, val_style)]
            }
        }
        MemoryCellMode::PercentOnly => {
            let pct = round_pct_f64(frac);
            if width >= 5 {
                let digits = pad_left(&pct.to_string(), width - 3);
                if digits.len() < width {
                    let trailing = width - digits.len() - 1;
                    return vec![
                        CellSpan::new(digits, val_style),
                        CellSpan::new(format!("%{}", " ".repeat(trailing)), dim_style),
                    ];
                }
            }
            vec![exact_span(&format!("{pct}%"), width, val_style)]
        }
    }
}

/// Renders an overview power cell of exact `width` cells with a dimmed `'W'` unit suffix.
#[must_use]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn power_cell(
    power_w: Reading<f32>,
    throttled: bool,
    width: usize,
    pal: &Palette,
) -> Vec<CellSpan> {
    if width == 0 {
        return Vec::new();
    }
    let dim_style = Style::new().fg(pal.dim);
    let Some(val) = power_w.value().filter(|v| v.is_finite()) else {
        return dash_cell(width, dim_style);
    };
    let watts = val.max(0.0).round() as u32;
    let val_style = Style::new().fg(if throttled { pal.warn } else { pal.text });
    let digits = if width >= 5 {
        pad_left(&watts.to_string(), 3)
    } else {
        watts.to_string()
    };
    if digits.len() < width {
        let trailing = width - digits.len() - 1;
        vec![
            CellSpan::new(digits, val_style),
            CellSpan::new(format!("W{}", " ".repeat(trailing)), dim_style),
        ]
    } else {
        vec![exact_span(&format!("{watts}W"), width, val_style)]
    }
}

/// Renders an overview temperature cell of exact `width` cells with a dimmed `'°'` suffix.
#[must_use]
#[expect(clippy::cast_possible_truncation)]
pub fn temp_cell(temp_c: Reading<f32>, width: usize, pal: &Palette) -> Vec<CellSpan> {
    if width == 0 {
        return Vec::new();
    }
    let dim_style = Style::new().fg(pal.dim);
    let Some(val) = temp_c.value().filter(|v| v.is_finite()) else {
        return dash_cell(width, dim_style);
    };
    let deg = val.round() as i32;
    let fg = if deg >= 85 {
        pal.bad
    } else if deg >= 80 {
        pal.warn
    } else {
        pal.text
    };
    let val_style = Style::new().fg(fg);
    let digits = deg.to_string();
    if digits.len() < width {
        let trailing = width - digits.len() - 1;
        vec![
            CellSpan::new(digits, val_style),
            CellSpan::new(format!("°{}", " ".repeat(trailing)), dim_style),
        ]
    } else {
        vec![exact_span(&format!("{deg}°"), width, val_style)]
    }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn nvlink_raw_rate_fallback(bps: f64, width: usize, pal: &Palette) -> Vec<CellSpan> {
    let text_style = Style::new().fg(pal.text);
    let dim_style = Style::new().fg(pal.dim);
    let gbs = bps / 1.0e9;
    if width >= 11 {
        let num = format!("{gbs:.1}");
        if num.len() + 6 <= width {
            let lead = width - num.len() - 6;
            let mut spans = Vec::with_capacity(3);
            if lead > 0 {
                spans.push(CellSpan::blank(lead));
            }
            spans.push(CellSpan::new(num, text_style));
            spans.push(CellSpan::new(" GB/s ", dim_style));
            return spans;
        }
    }
    let whole = gbs.round() as u64;
    let num = whole.to_string();
    if num.len() + 2 <= width {
        let lead = width - num.len() - 2;
        let mut spans = Vec::with_capacity(3);
        if lead > 0 {
            spans.push(CellSpan::blank(lead));
        }
        spans.push(CellSpan::new(num, text_style));
        spans.push(CellSpan::new("G ", dim_style));
        return spans;
    }
    vec![exact_span(&format!("{whole}G"), width, text_style)]
}

/// Renders an `NVLink` throughput cell of exact `width` cells for the links table.
#[must_use]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn nvlink_cell(
    bytes_per_s: Reading<f64>,
    cap_bytes_per_s: Option<f64>,
    width: usize,
    scheme: ColorScheme,
    depth: ColorDepth,
    pal: &Palette,
) -> Vec<CellSpan> {
    if width == 0 {
        return Vec::new();
    }
    let dim_style = Style::new().fg(pal.dim);
    let Some(bps) = bytes_per_s.value().filter(|v| v.is_finite()) else {
        return dash_cell(width, dim_style);
    };
    let text_style = Style::new().fg(pal.text);
    let bps = bps.max(0.0);

    let Some(cap) = cap_bytes_per_s.filter(|&c| c > 0.0 && c.is_finite()) else {
        return nvlink_raw_rate_fallback(bps, width, pal);
    };

    let frac = (bps / cap).clamp(0.0, 1.0);
    let pct = round_pct_f64(frac);
    let pct_digits = format!("{pct:>3}");
    match links_cell_mode(width) {
        LinksCellMode::BarPctAndRate => {
            let bar = styled_bar(
                frac as f32,
                10,
                scheme,
                depth,
                MetricHue::Nvlink,
                Tone::Text,
            );
            let gbs = (bps / 1.0e9).round() as u64;
            let gbs_digits = pad_left(&gbs.to_string(), 4);
            let used = 10 + 1 + 3 + 1 + 1 + gbs_digits.len() + 5;
            if used <= width {
                let trailing = width - used;
                vec![
                    bar,
                    CellSpan::new(format!(" {pct_digits}"), text_style),
                    CellSpan::new("% ", dim_style),
                    CellSpan::new(gbs_digits, text_style),
                    CellSpan::new(format!(" GB/s{}", " ".repeat(trailing)), dim_style),
                ]
            } else {
                vec![
                    bar,
                    exact_span(
                        &format!(" {pct_digits}% {gbs} GB/s"),
                        width - 10,
                        text_style,
                    ),
                ]
            }
        }
        LinksCellMode::BarAndPct { bar_width } => {
            let bar = styled_bar(
                frac as f32,
                bar_width,
                scheme,
                depth,
                MetricHue::Nvlink,
                Tone::Text,
            );
            vec![
                bar,
                CellSpan::new(format!(" {pct_digits}"), text_style),
                CellSpan::new("%  ", dim_style),
            ]
        }
        LinksCellMode::PctOnly => {
            if width >= 6 {
                let lead = width - 6;
                let mut spans = Vec::with_capacity(3);
                if lead > 0 {
                    spans.push(CellSpan::blank(lead));
                }
                spans.push(CellSpan::new(pct_digits, text_style));
                spans.push(CellSpan::new("%  ", dim_style));
                spans
            } else {
                vec![exact_span(&format!("{pct}%"), width, text_style)]
            }
        }
    }
}

/// Formats bidirectional `↑tx ↓rx` throughput in `GB/s` into exact `width` cells.
#[must_use]
pub fn up_down_gbs_cell(
    tx_bps: Option<f64>,
    rx_bps: Option<f64>,
    width: usize,
    pal: &Palette,
) -> Vec<CellSpan> {
    if width == 0 {
        return Vec::new();
    }
    let dim_style = Style::new().fg(pal.dim);
    let tx = tx_bps.filter(|v| v.is_finite()).map(|v| v.max(0.0) / 1.0e9);
    let rx = rx_bps.filter(|v| v.is_finite()).map(|v| v.max(0.0) / 1.0e9);
    if tx.is_none() && rx.is_none() {
        return dash_cell(width, dim_style);
    }

    let compact = tx.is_some_and(|v| v >= 100.0) || rx.is_some_and(|v| v >= 100.0);
    let fmt_one = |val: Option<f64>| -> (String, bool) {
        match val {
            Some(v) if compact => (format!("{v:.0}"), true),
            Some(v) => (format!("{v:.1}"), true),
            None => ("–".to_owned(), false),
        }
    };
    let (tx_s, tx_ok) = fmt_one(tx);
    let (rx_s, rx_ok) = fmt_one(rx);
    let text_style = Style::new().fg(pal.text);
    let total_w = 1 + cell_width(&tx_s) + 2 + cell_width(&rx_s);
    if total_w <= width {
        let mut spans = vec![
            CellSpan::new("↑", dim_style),
            CellSpan::new(tx_s, if tx_ok { text_style } else { dim_style }),
            CellSpan::new(" ↓", dim_style),
            CellSpan::new(rx_s, if rx_ok { text_style } else { dim_style }),
        ];
        if total_w < width {
            spans.push(CellSpan::blank(width - total_w));
        }
        spans
    } else {
        vec![exact_span(&format!("↑{tx_s} ↓{rx_s}"), width, text_style)]
    }
}

/// Formats a byte count into a compact `(number, unit)` pair such as `("71.2", "G")` or `("512", "M")`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn format_bytes_parts(bytes: u64) -> (String, &'static str) {
    let gib = (bytes as f64) / GIB_F64;
    if gib >= 100.0 {
        (format!("{}", gib.round() as u64), "G")
    } else if gib >= 0.1 {
        (format!("{gib:.1}"), "G")
    } else {
        let mib = ((bytes as f64) / MIB_F64).round() as u64;
        (mib.to_string(), "M")
    }
}

/// Renders a right-padded `(number, unit)` cell of exact `width` cells with dimmed `unit`.
#[must_use]
pub fn number_unit_padded(
    number: &str,
    unit: &str,
    width: usize,
    number_style: Style,
    unit_style: Style,
) -> Vec<CellSpan> {
    if width == 0 {
        return Vec::new();
    }
    let nw = cell_width(number);
    let uw = cell_width(unit);
    if nw + uw < width {
        let trailing = width - nw - uw;
        vec![
            CellSpan::new(number.to_owned(), number_style),
            CellSpan::new(format!("{unit}{}", " ".repeat(trailing)), unit_style),
        ]
    } else {
        let combined = format!("{number}{unit}");
        vec![exact_span(&combined, width.saturating_sub(1), number_style)]
            .into_iter()
            .chain((width >= 1).then(|| CellSpan::blank(1)))
            .collect()
    }
}

/// Extracts `(medium_model, short_model)` display strings from a `DCGM` `GPU` product name.
///
/// For example, `"NVIDIA H100 80GB HBM3"` yields `("H100 80GB HBM3", "H100")`, and
/// `"NVIDIA RTX A6000"` yields `("RTX A6000", "RTX A6000")`.
#[must_use]
pub fn shorten_gpu_model(raw: &str) -> (String, String) {
    let mut s = raw.trim();
    for prefix in ["NVIDIA ", "nvidia ", "Tesla ", "GeForce ", "Quadro "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
        }
    }
    if s.is_empty() {
        return ("GPU".to_owned(), "GPU".to_owned());
    }
    let medium = s.to_owned();
    let mut tokens = s.split_whitespace();
    let first = tokens.next().unwrap_or("GPU");
    let short = if first.eq_ignore_ascii_case("RTX") || first.eq_ignore_ascii_case("GTX") {
        if let Some(second) = tokens.next() {
            format!("{first} {second}")
        } else {
            first.to_owned()
        }
    } else {
        first.split('-').next().unwrap_or(first).to_owned()
    };
    (medium, short)
}

/// Normalizes an 8-digit domain `PCI` bus id (`"00000000:18:00.0"`) to compact 4-digit lowercase
/// form (`"0000:18:00.0"`), returning trimmed `raw` unchanged if non-standard.
#[must_use]
pub fn compact_bdf(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('\0');
    if let Some((domain, rest)) = trimmed.split_once(':')
        && domain.len() == 8
        && let Some(short_dom) = domain.strip_prefix("0000")
        && short_dom.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return format!("{short_dom}:{rest}").to_ascii_lowercase();
    }
    trimmed.to_ascii_lowercase()
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::ui::CellLine;

    fn width_of(spans: &[CellSpan]) -> usize {
        CellLine::new(spans.to_vec()).cell_width()
    }

    fn text_of(spans: &[CellSpan]) -> String {
        CellLine::new(spans.to_vec()).plain_text()
    }

    #[test]
    fn rounding_tones_hues_and_ring_tail_sanitize_inputs() {
        assert_eq!(round_pct_f32(f32::NAN), 0);
        assert_eq!(round_pct_f32(-0.5), 0);
        assert_eq!(round_pct_f32(0.856), 86);
        assert_eq!(round_pct_f32(1.5), 100);

        assert_eq!(round_pct_f64(f64::INFINITY), 0);
        assert_eq!(round_pct_f64(0.954), 95);

        assert_eq!(hint_tone_to_ui(HintTone::Ok), Tone::Ok);
        assert_eq!(hint_tone_to_ui(HintTone::Warn), Tone::Warn);
        assert_eq!(hint_tone_to_ui(HintTone::Dim), Tone::Dim);

        for m in TimelineMetric::ALL {
            let _ = timeline_metric_hue(m);
        }

        let mut ring = Ring::with_capacity(6);
        ring.push(Some(0.25));
        ring.push(None);
        ring.push(Some(f32::NAN));
        ring.push(Some(0.75));
        assert_eq!(ring_tail_f32(&ring, 3), vec![0.0, 0.0, 0.75]);
    }

    #[test]
    fn metric_memory_power_and_temp_cells_hold_exact_widths_and_dim_units() {
        let pal = Palette::default();
        assert!(dash_cell(0, Style::default()).is_empty());
        assert_eq!(width_of(&dash_cell(2, Style::default())), 2);
        assert_eq!(width_of(&dash_cell(6, Style::default())), 6);

        for w in [0, 3, 5, 6, 10, 12, 16] {
            let ok = metric_ratio_cell(
                Some(0.86),
                w,
                ColorScheme::Metric,
                ColorDepth::TrueColor,
                MetricHue::Sm,
                &pal,
            );
            assert_eq!(width_of(&ok), w);
            let blank = metric_ratio_cell(
                None,
                w,
                ColorScheme::Metric,
                ColorDepth::TrueColor,
                MetricHue::Sm,
                &pal,
            );
            assert_eq!(width_of(&blank), w);
        }
        let m10 = metric_ratio_cell(
            Some(0.86),
            10,
            ColorScheme::Metric,
            ColorDepth::TrueColor,
            MetricHue::Sm,
            &pal,
        );
        assert_eq!(m10.last().unwrap().text, "% ");
        assert_eq!(m10.last().unwrap().style.fg, Some(pal.dim));

        let gib = 1_u64 << 30;
        for w in [0, 4, 6, 8, 13, 15] {
            for (u, t) in [
                (Reading::Blank, Reading::Value(80 * gib)),
                (Reading::Value(10), Reading::Value(0)),
                (Reading::Value(70 * gib), Reading::Value(80 * gib)),
                (Reading::Value(74 * gib), Reading::Value(80 * gib)),
                (Reading::Value(79 * gib), Reading::Value(80 * gib)),
                (Reading::Value(180 * gib), Reading::Value(192 * gib)),
                (
                    Reading::Value(1_200_000 * gib),
                    Reading::Value(2_000_000 * gib),
                ),
            ] {
                let spans = memory_cell(u, t, w, ColorScheme::Metric, ColorDepth::TrueColor, &pal);
                assert_eq!(width_of(&spans), w, "w={w} u={u:?} t={t:?}");
            }
        }

        for w in [0, 3, 5, 6] {
            assert_eq!(width_of(&power_cell(Reading::Blank, false, w, &pal)), w);
            assert_eq!(
                width_of(&power_cell(Reading::Value(688.0), true, w, &pal)),
                w
            );
            assert_eq!(
                width_of(&power_cell(Reading::Value(1250.0), false, w, &pal)),
                w
            );
            assert_eq!(width_of(&temp_cell(Reading::Unsupported, w, &pal)), w);
            assert_eq!(width_of(&temp_cell(Reading::Value(62.0), w, &pal)), w);
            assert_eq!(width_of(&temp_cell(Reading::Value(81.0), w, &pal)), w);
            assert_eq!(width_of(&temp_cell(Reading::Value(88.0), w, &pal)), w);
        }
    }

    #[test]
    fn nvlink_up_down_and_label_shorteners_cover_live_and_degraded_inputs() {
        let pal = Palette::default();
        for w in [0, 4, 6, 13, 17, 27] {
            assert_eq!(
                width_of(&nvlink_cell(
                    Reading::Unsupported,
                    None,
                    w,
                    ColorScheme::Metric,
                    ColorDepth::TrueColor,
                    &pal
                )),
                w
            );
            assert_eq!(
                width_of(&nvlink_cell(
                    Reading::Value(180.0e9),
                    Some(450.0e9),
                    w,
                    ColorScheme::Metric,
                    ColorDepth::TrueColor,
                    &pal
                )),
                w
            );
            assert_eq!(
                width_of(&nvlink_cell(
                    Reading::Value(180.0e9),
                    None,
                    w,
                    ColorScheme::Metric,
                    ColorDepth::TrueColor,
                    &pal
                )),
                w
            );
        }

        for w in [0, 6, 12] {
            assert_eq!(width_of(&up_down_gbs_cell(None, None, w, &pal)), w);
            assert_eq!(
                width_of(&up_down_gbs_cell(Some(18.4e9), Some(0.5e9), w, &pal)),
                w
            );
            assert_eq!(width_of(&up_down_gbs_cell(Some(121.0e9), None, w, &pal)), w);
        }

        assert_eq!(format_bytes_parts(64 << 20), ("64".to_owned(), "M"));
        assert_eq!(format_bytes_parts(512 << 20), ("0.5".to_owned(), "G"));
        assert_eq!(format_bytes_parts(18 << 30), ("18.0".to_owned(), "G"));
        assert_eq!(format_bytes_parts(128 << 30), ("128".to_owned(), "G"));

        let padded = number_unit_padded("71.2", "G", 8, Style::default(), Style::new().fg(pal.dim));
        assert_eq!(width_of(&padded), 8);
        assert_eq!(text_of(&padded), "71.2G   ");
        assert_eq!(
            width_of(&number_unit_padded(
                "123456",
                "GB",
                5,
                Style::default(),
                Style::default()
            )),
            5
        );

        assert_eq!(
            shorten_gpu_model("NVIDIA H100 80GB HBM3"),
            ("H100 80GB HBM3".to_owned(), "H100".to_owned())
        );
        assert_eq!(
            shorten_gpu_model("NVIDIA A100-SXM4-80GB"),
            ("A100-SXM4-80GB".to_owned(), "A100".to_owned())
        );
        assert_eq!(
            shorten_gpu_model("NVIDIA RTX A6000"),
            ("RTX A6000".to_owned(), "RTX A6000".to_owned())
        );
        assert_eq!(
            shorten_gpu_model("  "),
            ("GPU".to_owned(), "GPU".to_owned())
        );

        assert_eq!(compact_bdf("00000000:18:00.0"), "0000:18:00.0");
        assert_eq!(compact_bdf("0000:AB:00.0"), "0000:ab:00.0");
    }
}
