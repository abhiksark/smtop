// src/ui/panel.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Panel boxes (bordered and borderless), scrollbar thumbs and horizontal block joining.

use std::ops::Range;

use ratatui::style::{Modifier, Style};

use crate::ui::palette::Palette;
use crate::ui::text::{CellLine, CellSpan, TitleSegment, fit_line_checked, title_fit};

/// Scrollbar viewport metrics used to place an accent `'┃'` thumb on a bordered panel's right edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrollThumb {
    /// Zero-based index of the first visible item.
    pub start: usize,
    /// Number of visible items in the window.
    pub visible: usize,
    /// Total number of items in the list.
    pub total: usize,
}

impl ScrollThumb {
    /// Creates a scrollbar state for a window `[start, start + visible)` within `total` items.
    #[must_use]
    pub const fn new(start: usize, visible: usize, total: usize) -> Self {
        Self {
            start,
            visible,
            total,
        }
    }

    /// Computes the body-row range (`0..inner_height`) covered by the scrollbar thumb,
    /// or `None` when all items already fit.
    #[must_use]
    pub fn row_range(self, inner_height: usize) -> Option<Range<usize>> {
        if inner_height == 0 || self.total == 0 || self.total <= self.visible {
            return None;
        }
        let total = self.total as u128;
        let ih = inner_height as u128;
        let vis = self.visible as u128;
        let start = (self.start.min(self.total)) as u128;

        let raw_len = usize::try_from((2 * vis * ih + total) / (2 * total)).unwrap_or(1);
        let len = raw_len.clamp(1, inner_height);
        let raw_top = usize::try_from((start * ih) / total).unwrap_or(0);
        let top = raw_top.min(inner_height - len);
        Some(top..(top + len))
    }
}

/// Configuration options for [`panel_box`] and [`panel_box_checked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanelOpts {
    /// Render a rounded four-sided border (`╭─╮`, `│ │`, `╰─╯`) when `true`,
    /// or a top title rule (`─ title ───`) when `false`.
    pub bordered: bool,
    /// Style applied to box borders and title rules.
    pub border_style: Style,
    /// Style applied to the `'┃'` scrollbar thumb on the right border.
    pub thumb_style: Style,
    /// Fallback style used when required title segments must be shortened with `'…'`.
    pub title_fallback_style: Style,
    /// Optional scrollbar viewport drawn on the right border when `bordered` is `true`.
    pub scroll_thumb: Option<ScrollThumb>,
    /// Suppress vertical overflow reporting when `lines.len() > inner_height`.
    pub allow_vertical_clip: bool,
}

impl Default for PanelOpts {
    fn default() -> Self {
        Self::from_palette(&Palette::default(), true)
    }
}

impl PanelOpts {
    /// Builds [`PanelOpts`] initialized with border, thumb and title colors from `palette`.
    #[must_use]
    pub const fn from_palette(palette: &Palette, bordered: bool) -> Self {
        Self {
            bordered,
            border_style: Style::new().fg(palette.border),
            thumb_style: Style::new().fg(palette.accent),
            title_fallback_style: Style::new().fg(palette.title).add_modifier(Modifier::BOLD),
            scroll_thumb: None,
            allow_vertical_clip: false,
        }
    }

    /// Sets the scrollbar state for the right border.
    #[must_use]
    pub const fn with_scroll(mut self, scroll: ScrollThumb) -> Self {
        self.scroll_thumb = Some(scroll);
        self
    }

    /// Sets whether vertical content clipping is intentional.
    #[must_use]
    pub const fn with_vertical_clip(mut self, allow: bool) -> Self {
        self.allow_vertical_clip = allow;
        self
    }
}

/// Recorded when a panel receives more content rows than its `inner_height` without
/// `allow_vertical_clip`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerticalOverflow {
    /// Number of content lines passed to the panel.
    pub content_lines: usize,
    /// Available interior body rows in the panel.
    pub inner_height: usize,
}

/// Diagnostic report returned alongside [`panel_box_checked`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PanelReport {
    /// Non-whitespace text accidentally clipped horizontally inside the panel body.
    pub horizontal_cuts: Vec<String>,
    /// Unintended vertical overflow when `lines.len() > inner_height && !opts.allow_vertical_clip`.
    pub vertical_overflow: Option<VerticalOverflow>,
}

impl PanelReport {
    /// Returns `true` when neither horizontal cuts nor unintended vertical overflow occurred.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.horizontal_cuts.is_empty() && self.vertical_overflow.is_none()
    }
}

fn build_top_row(title: &[TitleSegment], width: usize, opts: PanelOpts) -> CellLine {
    if opts.bordered {
        if width == 1 {
            return CellLine::new(vec![CellSpan::new("╭", opts.border_style)]);
        }
        if width >= 6 {
            let fitted = title_fit(title, width - 6, opts.title_fallback_style);
            let tw = fitted.cell_width();
            if tw > 0 {
                let mut spans = Vec::with_capacity(fitted.spans.len() + 2);
                spans.push(CellSpan::new("╭─ ", opts.border_style));
                spans.extend(fitted.spans);
                spans.push(CellSpan::new(
                    format!(" {}─╮", "─".repeat(width - 6 - tw)),
                    opts.border_style,
                ));
                return CellLine::new(spans);
            }
        }
        CellLine::new(vec![CellSpan::new(
            format!("╭{}╮", "─".repeat(width - 2)),
            opts.border_style,
        )])
    } else {
        if width >= 3 {
            let fitted = title_fit(title, width - 3, opts.title_fallback_style);
            let tw = fitted.cell_width();
            if tw > 0 {
                let mut spans = Vec::with_capacity(fitted.spans.len() + 2);
                spans.push(CellSpan::new("─ ", opts.border_style));
                spans.extend(fitted.spans);
                spans.push(CellSpan::new(
                    format!(" {}", "─".repeat(width - 3 - tw)),
                    opts.border_style,
                ));
                return CellLine::new(spans);
            }
        }
        CellLine::new(vec![CellSpan::new("─".repeat(width), opts.border_style)])
    }
}

/// Renders a titled panel of `height` lines and `width` cells per line, returning
/// a [`PanelReport`] of any accidental horizontal cuts or vertical overflow.
#[must_use]
pub fn panel_box_checked(
    title: &[TitleSegment],
    lines: &[CellLine],
    width: usize,
    height: usize,
    opts: PanelOpts,
) -> (Vec<CellLine>, PanelReport) {
    let border_rows = if opts.bordered { 2 } else { 1 };
    let inner_height = height.saturating_sub(border_rows);
    let vertical_overflow =
        (lines.len() > inner_height && !opts.allow_vertical_clip).then_some(VerticalOverflow {
            content_lines: lines.len(),
            inner_height,
        });

    if height == 0 {
        return (
            Vec::new(),
            PanelReport {
                horizontal_cuts: Vec::new(),
                vertical_overflow,
            },
        );
    }
    if width == 0 {
        return (
            vec![CellLine::default(); height],
            PanelReport {
                horizontal_cuts: Vec::new(),
                vertical_overflow,
            },
        );
    }

    let mut out = Vec::with_capacity(height);
    let mut horizontal_cuts = Vec::new();

    out.push(build_top_row(title, width, opts));

    let inner_width = if opts.bordered {
        width.saturating_sub(2)
    } else {
        width
    };
    let thumb_range = opts.scroll_thumb.and_then(|s| s.row_range(inner_height));
    let empty = CellLine::default();

    for row_idx in 0..inner_height {
        let src = lines.get(row_idx).unwrap_or(&empty);
        let (fitted, cuts) = fit_line_checked(src, inner_width);
        horizontal_cuts.extend(cuts);

        if !opts.bordered {
            out.push(fitted);
        } else if width == 1 {
            out.push(CellLine::new(vec![CellSpan::new("│", opts.border_style)]));
        } else {
            let on_thumb = thumb_range.as_ref().is_some_and(|r| r.contains(&row_idx));
            let right_edge = if on_thumb {
                CellSpan::new("┃", opts.thumb_style)
            } else {
                CellSpan::new("│", opts.border_style)
            };
            let mut spans = Vec::with_capacity(fitted.spans.len() + 2);
            spans.push(CellSpan::new("│", opts.border_style));
            spans.extend(fitted.spans);
            spans.push(right_edge);
            out.push(CellLine::new(spans));
        }
    }

    if opts.bordered && height >= 2 {
        let bottom = if width == 1 {
            CellSpan::new("╰", opts.border_style)
        } else {
            CellSpan::new(format!("╰{}╯", "─".repeat(width - 2)), opts.border_style)
        };
        out.push(CellLine::new(vec![bottom]));
    }

    (
        out,
        PanelReport {
            horizontal_cuts,
            vertical_overflow,
        },
    )
}

/// Renders a titled panel guaranteed to contain `height` lines of `width` cells each.
#[must_use]
pub fn panel_box(
    title: &[TitleSegment],
    lines: &[CellLine],
    width: usize,
    height: usize,
    opts: PanelOpts,
) -> Vec<CellLine> {
    panel_box_checked(title, lines, width, height, opts).0
}

/// Joins side-by-side `(width, lines)` column blocks into unified rows of sum width,
/// returning any accidental horizontal cuts from fitting block lines.
#[must_use]
pub fn hjoin_checked(blocks: &[(usize, Vec<CellLine>)]) -> (Vec<CellLine>, Vec<String>) {
    let max_h = blocks
        .iter()
        .map(|(_, lines)| lines.len())
        .max()
        .unwrap_or(0);
    let mut out = Vec::with_capacity(max_h);
    let mut cuts = Vec::new();

    for row in 0..max_h {
        let mut spans = Vec::new();
        for (block_width, block_lines) in blocks {
            if let Some(line) = block_lines.get(row) {
                let (fitted, row_cuts) = fit_line_checked(line, *block_width);
                cuts.extend(row_cuts);
                spans.extend(fitted.spans);
            } else if *block_width > 0 {
                spans.push(CellSpan::blank(*block_width));
            }
        }
        out.push(CellLine::new(spans));
    }

    (out, cuts)
}

/// Joins side-by-side `(width, lines)` column blocks into unified rows of sum width.
#[must_use]
pub fn hjoin(blocks: &[(usize, Vec<CellLine>)]) -> Vec<CellLine> {
    hjoin_checked(blocks).0
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::ui::palette::{ColorDepth, Palette};

    #[test]
    fn bordered_panel_renders_corners_title_body_and_scrollbar_thumb() {
        let pal = Palette::default();
        let title = [
            TitleSegment::keep("gpus", Style::new().fg(pal.title)),
            TitleSegment::droppable(" · extra detail", Style::new().fg(pal.dim), 1),
        ];
        let body = vec![
            CellLine::from(vec![CellSpan::plain(" row 0")]),
            CellLine::from(vec![CellSpan::plain(" row 1")]),
            CellLine::from(vec![CellSpan::plain(" row 2")]),
            CellLine::from(vec![CellSpan::plain(" row 3")]),
        ];
        let opts = PanelOpts::default().with_scroll(ScrollThumb::new(2, 4, 8));
        let (rendered, report) = panel_box_checked(&title, &body, 16, 6, opts);
        assert!(report.is_clean());
        assert_eq!(rendered.len(), 6);
        for line in &rendered {
            assert_eq!(line.cell_width(), 16);
        }
        assert!(rendered[0].plain_text().starts_with("╭─ gpus "));
        assert!(rendered[0].plain_text().ends_with("─╮"));
        assert_eq!(rendered[5].plain_text(), "╰──────────────╯");

        // Scrollbar thumb '┃' appears on the right border for covered rows, '│' elsewhere.
        let right_chars: Vec<char> = rendered[1..5]
            .iter()
            .filter_map(|l| l.plain_text().chars().last())
            .collect();
        assert!(right_chars.contains(&'┃'));
        assert!(right_chars.contains(&'│'));

        // Edge cases on ScrollThumb::row_range.
        assert_eq!(ScrollThumb::new(0, 0, 0).row_range(4), None);
        assert_eq!(ScrollThumb::new(0, 2, 5).row_range(0), None);
        assert_eq!(ScrollThumb::new(0, 4, 4).row_range(4), None);
        assert_eq!(ScrollThumb::new(99, 2, 10).row_range(5), Some(4..5));

        // When all rows fit (total <= visible), no '┃' thumb is drawn.
        let no_scroll = panel_box(
            &title,
            &body,
            16,
            6,
            PanelOpts::default().with_scroll(ScrollThumb::new(0, 4, 4)),
        );
        for line in &no_scroll[1..5] {
            assert!(line.plain_text().ends_with('│'));
        }
    }

    #[test]
    fn borderless_panel_and_overflow_reporting() {
        let pal = Palette::new(ColorDepth::Ansi256);
        let title = [TitleSegment::keep("history", Style::new().fg(pal.title))];
        let body = vec![
            CellLine::from(vec![CellSpan::plain("line 1")]),
            CellLine::from(vec![CellSpan::plain("line 2")]),
            CellLine::from(vec![CellSpan::plain("line 3 overflow")]),
        ];

        // Height 3 borderless -> 1 title rule + 2 body rows -> 3 > 2 triggers vertical_overflow!
        let opts = PanelOpts::from_palette(&pal, false);
        let (rendered, report) = panel_box_checked(&title, &body, 12, 3, opts);
        assert_eq!(rendered.len(), 3);
        for line in &rendered {
            assert_eq!(line.cell_width(), 12);
        }
        assert!(rendered[0].plain_text().starts_with("─ history ─"));
        assert_eq!(
            report.vertical_overflow,
            Some(VerticalOverflow {
                content_lines: 3,
                inner_height: 2,
            })
        );
        assert!(!report.is_clean());

        let wide_body = vec![
            CellLine::from(vec![CellSpan::plain("0123456789abcdef")]),
            CellLine::from(vec![CellSpan::plain("ok")]),
            CellLine::from(vec![CellSpan::plain("extra")]),
        ];
        let (_, clipped_report) =
            panel_box_checked(&title, &wide_body, 10, 3, opts.with_vertical_clip(true));
        assert!(clipped_report.vertical_overflow.is_none());
        assert_eq!(clipped_report.horizontal_cuts, vec!["abcdef".to_owned()]);
    }

    #[test]
    fn panel_box_holds_exact_dimensions_at_all_small_edge_sizes() {
        let title = [TitleSegment::keep("gpu", Style::default())];
        let empty_title: [TitleSegment; 0] = [];
        let body = vec![CellLine::from(vec![CellSpan::plain("x")])];

        for bordered in [false, true] {
            let opts = PanelOpts {
                bordered,
                ..PanelOpts::default()
            };
            for w in 0..=8 {
                for h in 0..=4 {
                    for t in [&title[..], &empty_title[..]] {
                        let out = panel_box(t, &body, w, h, opts);
                        assert_eq!(out.len(), h, "bordered={bordered} w={w} h={h}");
                        for line in &out {
                            assert_eq!(line.cell_width(), w, "bordered={bordered} w={w} h={h}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hjoin_combines_columns_to_exact_sum_width() {
        assert!(hjoin(&[]).is_empty());

        let left = vec![
            CellLine::from(vec![CellSpan::plain("host")]),
            CellLine::from(vec![CellSpan::plain("CPU 38%")]),
        ];
        let right = vec![CellLine::from(vec![CellSpan::plain("torchrun")])];

        let (joined, cuts) = hjoin_checked(&[(10, left), (12, right)]);
        assert!(cuts.is_empty());
        assert_eq!(joined.len(), 2);
        assert_eq!(joined[0].cell_width(), 22);
        assert_eq!(joined[1].cell_width(), 22);
        assert_eq!(joined[0].plain_text(), "host      torchrun    ");
        assert_eq!(joined[1].plain_text(), "CPU 38%               ");

        let overflow_right = vec![CellLine::from(vec![CellSpan::plain("too_wide_value")])];
        let (joined2, cuts2) = hjoin_checked(&[(0, Vec::new()), (6, overflow_right)]);
        assert_eq!(joined2.len(), 1);
        assert_eq!(joined2[0].cell_width(), 6);
        assert_eq!(cuts2, vec!["de_value".to_owned()]);
    }
}
