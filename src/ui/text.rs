// src/ui/text.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Cell-accurate styled text and line-fitting primitives built on `unicode-width`.

use ratatui::style::Style;
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// Mouse click target attached to an interactive [`CellSpan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitTarget {
    /// Switch to top-level tab index (`0..4`).
    Tab(u8),
    /// Select a `GPU` row (or open detail if already selected).
    GpuRow(u32),
    /// Directly open the detail view for a `GPU`.
    OpenGpu(u32),
    /// Open the alerts view.
    Alerts,
    /// Switch the timeline view to metric index `0..5`.
    TimelineMetric(u8),
}

/// One styled run of text measured in terminal display cells.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CellSpan {
    /// `UTF-8` text content.
    pub text: String,
    /// Visual style (`fg`, `bg`, modifiers).
    pub style: Style,
    /// Marks intentional right-edge clipping so [`fit_line_checked`] does not flag it.
    pub clip_ok: bool,
    /// Optional mouse hit target covering this span's cells.
    pub target: Option<HitTarget>,
}

impl CellSpan {
    /// Creates a span with `text` and `style`.
    #[must_use]
    pub fn new(text: impl Into<String>, style: Style) -> Self {
        Self {
            text: text.into(),
            style,
            clip_ok: false,
            target: None,
        }
    }

    /// Creates an unstyled span.
    #[must_use]
    pub fn plain(text: impl Into<String>) -> Self {
        Self::new(text, Style::default())
    }

    /// Creates an unstyled span of `width` `ASCII` spaces.
    #[must_use]
    pub fn blank(width: usize) -> Self {
        Self::blank_styled(width, Style::default())
    }

    /// Creates a styled span of `width` `ASCII` spaces.
    #[must_use]
    pub fn blank_styled(width: usize, style: Style) -> Self {
        Self::new(" ".repeat(width), style)
    }

    /// Sets whether right-edge truncation of this span is intentional.
    #[must_use]
    pub const fn with_clip_ok(mut self, clip_ok: bool) -> Self {
        self.clip_ok = clip_ok;
        self
    }

    /// Attaches a mouse [`HitTarget`] to this span.
    #[must_use]
    pub const fn with_target(mut self, target: HitTarget) -> Self {
        self.target = Some(target);
        self
    }

    /// Returns the terminal display width of this span in cells.
    #[must_use]
    pub fn cell_width(&self) -> usize {
        cell_width(&self.text)
    }
}

impl From<&CellSpan> for Span<'static> {
    fn from(span: &CellSpan) -> Self {
        Self::styled(span.text.clone(), span.style)
    }
}

impl From<CellSpan> for Span<'static> {
    fn from(span: CellSpan) -> Self {
        Self::styled(span.text, span.style)
    }
}

/// One horizontal line of [`CellSpan`]s.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CellLine {
    /// Ordered spans from left to right.
    pub spans: Vec<CellSpan>,
}

impl CellLine {
    /// Wraps `spans` into a line.
    #[must_use]
    pub const fn new(spans: Vec<CellSpan>) -> Self {
        Self { spans }
    }

    /// Creates a line containing `width` unstyled spaces.
    #[must_use]
    pub fn blank(width: usize) -> Self {
        if width == 0 {
            Self::default()
        } else {
            Self {
                spans: vec![CellSpan::blank(width)],
            }
        }
    }

    /// Appends `span` to the right end of this line.
    pub fn push(&mut self, span: CellSpan) {
        self.spans.push(span);
    }

    /// Returns `true` when the line occupies zero terminal cells.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cell_width() == 0
    }

    /// Concatenates the plain text of all spans without styling.
    #[must_use]
    pub fn plain_text(&self) -> String {
        let cap: usize = self.spans.iter().map(|s| s.text.len()).sum();
        let mut out = String::with_capacity(cap);
        for span in &self.spans {
            out.push_str(&span.text);
        }
        out
    }

    /// Returns the total terminal display width of this line in cells.
    #[must_use]
    pub fn cell_width(&self) -> usize {
        self.spans.iter().map(CellSpan::cell_width).sum()
    }

    /// Returns the [`HitTarget`] at zero-based terminal column `col`, if any.
    #[must_use]
    pub fn hit_at(&self, col: usize) -> Option<HitTarget> {
        let mut cursor = 0;
        for span in &self.spans {
            let w = span.cell_width();
            if col < cursor + w {
                return span.target;
            }
            cursor += w;
        }
        None
    }

    /// Converts this line into a `ratatui` [`Line`].
    #[must_use]
    pub fn to_ratatui_line(&self) -> Line<'static> {
        Line::from(
            self.spans
                .iter()
                .map(Span::from)
                .collect::<Vec<Span<'static>>>(),
        )
    }
}

impl From<Vec<CellSpan>> for CellLine {
    fn from(spans: Vec<CellSpan>) -> Self {
        Self { spans }
    }
}

impl From<&CellLine> for Line<'static> {
    fn from(line: &CellLine) -> Self {
        line.to_ratatui_line()
    }
}

impl From<CellLine> for Line<'static> {
    fn from(line: CellLine) -> Self {
        Self::from(
            line.spans
                .into_iter()
                .map(Span::from)
                .collect::<Vec<Span<'static>>>(),
        )
    }
}

/// One candidate segment of a panel title with an optional drop priority.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TitleSegment {
    /// Segment text.
    pub text: String,
    /// Segment style.
    pub style: Style,
    /// Higher ranks are dropped first when a title exceeds available width; `None` is kept.
    pub drop_rank: Option<u8>,
    /// Optional mouse click target attached to this title segment.
    pub target: Option<HitTarget>,
}

impl TitleSegment {
    /// Creates a title segment with an explicit `drop_rank`.
    #[must_use]
    pub fn new(text: impl Into<String>, style: Style, drop_rank: Option<u8>) -> Self {
        Self {
            text: text.into(),
            style,
            drop_rank,
            target: None,
        }
    }

    /// Creates a required title segment (`drop_rank: None`).
    #[must_use]
    pub fn keep(text: impl Into<String>, style: Style) -> Self {
        Self::new(text, style, None)
    }

    /// Creates an optional title segment dropped according to `rank` (highest first).
    #[must_use]
    pub fn droppable(text: impl Into<String>, style: Style, rank: u8) -> Self {
        Self::new(text, style, Some(rank))
    }

    /// Attaches an interactive mouse hit `target` to this title segment.
    #[must_use]
    pub const fn with_target(mut self, target: HitTarget) -> Self {
        self.target = Some(target);
        self
    }
}

/// Returns the display width of `text` in terminal cells.
#[must_use]
pub fn cell_width(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}

/// Returns the display width of a single character `ch` in terminal cells.
#[must_use]
pub fn char_width(ch: char) -> usize {
    UnicodeWidthChar::width(ch).unwrap_or(0)
}

/// Returns the longest prefix of `text` whose display width does not exceed `max_cells`,
/// along with that prefix's display width in cells.
fn take_prefix_cells(text: &str, max_cells: usize) -> (&str, usize) {
    if max_cells == 0 || text.is_empty() {
        return ("", 0);
    }
    let mut end = 0;
    let mut used = 0;
    for (idx, ch) in text.char_indices() {
        let next_end = idx + ch.len_utf8();
        let candidate = &text[..next_end];
        let w = UnicodeWidthStr::width(candidate);
        if w > max_cells {
            break;
        }
        end = next_end;
        used = w;
    }
    (&text[..end], used)
}

/// Shortens `text` with a deliberate `'…'` when `cell_width(text) > max_cells`.
///
/// When a wide two-cell character (`CJK` or emoji) cannot fit in the one remaining cell
/// before `'…'`, a trailing space is emitted so the shortened string occupies `max_cells`
/// cells cleanly.
#[must_use]
pub fn ellipsis(text: &str, max_cells: usize) -> String {
    if max_cells == 0 {
        return String::new();
    }
    if cell_width(text) <= max_cells {
        return text.to_owned();
    }
    let (prefix, used) = take_prefix_cells(text, max_cells - 1);
    let pad = max_cells - 1 - used;
    let mut out = String::with_capacity(prefix.len() + '…'.len_utf8() + pad);
    out.push_str(prefix);
    out.push('…');
    for _ in 0..pad {
        out.push(' ');
    }
    out
}

/// Right-pads `text` with `ASCII` spaces up to at least `width` terminal cells.
#[must_use]
pub fn pad_right(text: &str, width: usize) -> String {
    let w = cell_width(text);
    if w >= width {
        return text.to_owned();
    }
    let pad = width - w;
    let mut out = String::with_capacity(text.len() + pad);
    out.push_str(text);
    for _ in 0..pad {
        out.push(' ');
    }
    out
}

/// Left-pads `text` with `ASCII` spaces up to at least `width` terminal cells.
#[must_use]
pub fn pad_left(text: &str, width: usize) -> String {
    let w = cell_width(text);
    if w >= width {
        return text.to_owned();
    }
    let pad = width - w;
    let mut out = String::with_capacity(text.len() + pad);
    for _ in 0..pad {
        out.push(' ');
    }
    out.push_str(text);
    out
}

/// Formats `text` to occupy `width` terminal cells, shortening with [`ellipsis`] and right-padding.
#[must_use]
pub fn exact_span(text: &str, width: usize, style: Style) -> CellSpan {
    CellSpan::new(pad_right(&ellipsis(text, width), width), style)
}

/// Pads or truncates `line` to `width` terminal cells, returning any non-whitespace
/// lost text from spans without `clip_ok: true`.
#[must_use]
pub fn fit_line_checked(line: &CellLine, width: usize) -> (CellLine, Vec<String>) {
    let mut out = Vec::with_capacity(line.spans.len() + 1);
    let mut cuts = Vec::new();
    let mut used = 0;

    for span in &line.spans {
        if span.text.is_empty() {
            continue;
        }
        let k = span.cell_width();
        if used + k <= width {
            out.push(span.clone());
            used += k;
            continue;
        }
        let room = width - used;
        let lost = if room > 0 {
            let (prefix, fit_w) = take_prefix_cells(&span.text, room);
            let mut clipped_text = String::with_capacity(prefix.len() + (room - fit_w));
            clipped_text.push_str(prefix);
            for _ in 0..(room - fit_w) {
                clipped_text.push(' ');
            }
            let mut clipped = span.clone();
            clipped.text = clipped_text;
            out.push(clipped);
            &span.text[prefix.len()..]
        } else {
            &span.text
        };
        if !span.clip_ok && !lost.trim().is_empty() {
            cuts.push(lost.to_owned());
        }
        used = width;
    }

    if used < width {
        out.push(CellSpan::blank(width - used));
    }

    (CellLine::new(out), cuts)
}

/// Pads or truncates `line` to `width` terminal cells.
#[must_use]
pub fn fit_line(line: &CellLine, width: usize) -> CellLine {
    fit_line_checked(line, width).0
}

/// Coalesces adjacent spans that share identical style, `clip_ok` and `target`.
#[must_use]
pub fn merge_adjacent(line: CellLine) -> CellLine {
    let mut out: Vec<CellSpan> = Vec::with_capacity(line.spans.len());
    for span in line.spans {
        if span.text.is_empty() {
            continue;
        }
        if let Some(prev) = out.last_mut()
            && prev.style == span.style
            && prev.clip_ok == span.clip_ok
            && prev.target == span.target
        {
            prev.text.push_str(&span.text);
        } else {
            out.push(span);
        }
    }
    CellLine::new(out)
}

/// Places `left` flush-left and `right` flush-right across `width` cells.
///
/// Inserts `width - left.cell_width() - right.cell_width()` spaces between them when
/// both fit. If `left` and `right` together exceed `width`, no padding is inserted so a
/// downstream [`fit_line_checked`] call can still detect any accidental truncation.
#[must_use]
pub fn left_right(left: CellLine, right: CellLine, width: usize) -> CellLine {
    let lw = left.cell_width();
    let rw = right.cell_width();
    let gap = width.saturating_sub(lw + rw);
    let mut spans = Vec::with_capacity(left.spans.len() + right.spans.len() + usize::from(gap > 0));
    spans.extend(left.spans);
    if gap > 0 {
        spans.push(CellSpan::blank(gap));
    }
    spans.extend(right.spans);
    CellLine::new(spans)
}

/// Wraps `text` on whitespace boundaries so every output line is at most `width` cells wide.
///
/// Individual words wider than `width` are shortened with [`ellipsis`].
#[must_use]
pub fn word_wrap(text: &str, width: usize) -> Vec<String> {
    if width == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut current = String::new();
    let mut current_w = 0;

    for raw_word in text.split_whitespace() {
        let word_w = cell_width(raw_word);
        let (word, w): (std::borrow::Cow<'_, str>, usize) = if word_w > width {
            let s = ellipsis(raw_word, width);
            let sw = cell_width(&s);
            (std::borrow::Cow::Owned(s), sw)
        } else {
            (std::borrow::Cow::Borrowed(raw_word), word_w)
        };

        if current.is_empty() {
            current.push_str(&word);
            current_w = w;
        } else if current_w + 1 + w <= width {
            current.push(' ');
            current.push_str(&word);
            current_w += 1 + w;
        } else {
            out.push(std::mem::take(&mut current));
            current.push_str(&word);
            current_w = w;
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Fits `segments` into `max_width` cells by dropping highest `drop_rank` segments first,
/// falling back to [`ellipsis`] with `fallback_style` if required segments still exceed `max_width`.
#[must_use]
pub fn title_fit(segments: &[TitleSegment], max_width: usize, fallback_style: Style) -> CellLine {
    if max_width == 0 {
        return CellLine::default();
    }

    let mut kept: Vec<&TitleSegment> = segments.iter().filter(|s| !s.text.is_empty()).collect();
    let mut total_w: usize = kept.iter().map(|s| cell_width(&s.text)).sum();

    while total_w > max_width {
        let mut drop_idx: Option<usize> = None;
        let mut best_rank: Option<u8> = None;
        for (i, seg) in kept.iter().enumerate() {
            if let Some(rank) = seg.drop_rank
                && best_rank.is_none_or(|b| rank > b)
            {
                best_rank = Some(rank);
                drop_idx = Some(i);
            }
        }
        let Some(idx) = drop_idx else {
            break;
        };
        total_w -= cell_width(&kept[idx].text);
        kept.remove(idx);
    }

    if total_w > max_width {
        let mut joined = String::with_capacity(kept.iter().map(|s| s.text.len()).sum());
        for seg in &kept {
            joined.push_str(&seg.text);
        }
        return CellLine::new(vec![CellSpan::new(
            ellipsis(&joined, max_width),
            fallback_style,
        )]);
    }

    CellLine::new(
        kept.into_iter()
            .map(|seg| {
                let span = CellSpan::new(seg.text.clone(), seg.style);
                if let Some(target) = seg.target {
                    span.with_target(target)
                } else {
                    span
                }
            })
            .collect(),
    )
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use ratatui::style::{Color, Modifier};

    use super::*;

    #[test]
    fn cell_and_char_width_measure_terminal_cells() {
        assert_eq!(cell_width("GPU 0"), 5);
        assert_eq!(cell_width("╭─╮│╰╯┃├└"), 9);
        assert_eq!(cell_width("⠀⠁⠂⠃⣿"), 5);
        assert_eq!(cell_width("…✓✗▸◆▲"), 6);
        assert_eq!(cell_width("漢字"), 4);
        assert_eq!(cell_width("🚀"), 2);
        assert_eq!(cell_width("e\u{0301}"), 1);
        assert_eq!(char_width('A'), 1);
        assert_eq!(char_width('漢'), 2);
        assert_eq!(char_width('\u{0301}'), 0);
        assert_eq!(char_width('\n'), 0);
    }

    #[test]
    fn ellipsis_handles_ascii_box_braille_and_wide_chars() {
        assert_eq!(ellipsis("compute", 0), "");
        assert_eq!(ellipsis("", 4), "");
        assert_eq!(ellipsis("compute", 7), "compute");
        assert_eq!(ellipsis("compute", 10), "compute");
        assert_eq!(ellipsis("compute", 6), "compu…");
        assert_eq!(ellipsis("compute", 1), "…");

        // Wide 2-cell CJK characters: when 1 cell remains before '…', pad with space.
        let cjk4 = ellipsis("漢字テスト", 4);
        assert_eq!(cjk4, "漢… ");
        assert_eq!(cell_width(&cjk4), 4);

        let cjk3 = ellipsis("漢字テスト", 3);
        assert_eq!(cjk3, "漢…");
        assert_eq!(cell_width(&cjk3), 3);

        let cjk2 = ellipsis("漢字テスト", 2);
        assert_eq!(cjk2, "… ");
        assert_eq!(cell_width(&cjk2), 2);

        let cjk1 = ellipsis("漢字テスト", 1);
        assert_eq!(cjk1, "…");
        assert_eq!(cell_width(&cjk1), 1);

        // Combining mark stays attached to its base character.
        let comb = ellipsis("e\u{0301}clair", 2);
        assert_eq!(comb, "e\u{0301}…");
        assert_eq!(cell_width(&comb), 2);
    }

    #[test]
    fn pad_and_exact_span_guarantee_exact_cell_widths() {
        assert_eq!(pad_right("SM", 5), "SM   ");
        assert_eq!(pad_right("SM active", 5), "SM active");
        assert_eq!(pad_right("漢", 4), "漢  ");
        assert_eq!(pad_left("86%", 5), "  86%");
        assert_eq!(pad_left("100%", 3), "100%");

        let st = Style::default().fg(Color::Cyan);
        let s1 = exact_span("NVLink", 10, st);
        assert_eq!(s1.text, "NVLink    ");
        assert_eq!(s1.cell_width(), 10);

        let s2 = exact_span("漢字テスト", 4, st);
        assert_eq!(s2.text, "漢… ");
        assert_eq!(s2.cell_width(), 4);
    }

    #[test]
    fn fit_line_checked_pads_truncates_and_detects_accidental_cuts() {
        let s_ok = Style::default().fg(Color::Green);
        let s_dim = Style::default().fg(Color::DarkGray);

        // Short line (including an empty span) gets right-padded with spaces and zero cuts.
        let short = CellLine::from(vec![CellSpan::plain(""), CellSpan::new("GPU0", s_ok)]);
        let (fitted, cuts) = fit_line_checked(&short, 8);
        assert!(cuts.is_empty());
        assert_eq!(fitted.cell_width(), 8);
        assert_eq!(fitted.plain_text(), "GPU0    ");

        // Overflowing non-whitespace span without clip_ok reports the lost substring.
        let long = CellLine::from(vec![
            CellSpan::new("GPU0 ", s_ok),
            CellSpan::new("power cap", s_dim),
            CellSpan::new("extra", s_dim),
        ]);
        let (fitted, cuts) = fit_line_checked(&long, 8);
        assert_eq!(fitted.cell_width(), 8);
        assert_eq!(fitted.plain_text(), "GPU0 pow");
        assert_eq!(cuts, vec!["er cap".to_owned(), "extra".to_owned()]);

        // Trailing whitespace cut is NOT flagged as an accidental cut.
        let trailing_ws = CellLine::from(vec![CellSpan::new("GPU0    ", s_ok)]);
        let (fitted, cuts) = fit_line_checked(&trailing_ws, 5);
        assert_eq!(fitted.cell_width(), 5);
        assert!(cuts.is_empty());

        // Intentional clip_ok suppresses cut reporting.
        let intentional = CellLine::from(vec![CellSpan::new(" ? why", s_dim).with_clip_ok(true)]);
        let (fitted, cuts) = fit_line_checked(&intentional, 3);
        assert_eq!(fitted.cell_width(), 3);
        assert_eq!(fitted.plain_text(), " ? ");
        assert!(cuts.is_empty());

        // Wide CJK boundary inside fit_line_checked pads the split cell safely.
        let wide = CellLine::from(vec![CellSpan::new("漢字", s_ok)]);
        let (fitted, cuts) = fit_line_checked(&wide, 3);
        assert_eq!(fitted.cell_width(), 3);
        assert_eq!(fitted.plain_text(), "漢 ");
        assert_eq!(cuts, vec!["字".to_owned()]);

        assert_eq!(fit_line(&short, 6).cell_width(), 6);
        assert_eq!(fit_line(&wide, 0).cell_width(), 0);
    }

    #[test]
    fn merge_adjacent_left_right_and_hit_testing() {
        let st = Style::default().fg(Color::White);
        let mut line = CellLine::new(Vec::new());
        assert!(line.is_empty());
        line.push(CellSpan::plain(""));
        line.push(CellSpan::new("ab", st).with_target(HitTarget::Tab(0)));
        line.push(CellSpan::new("cd", st).with_target(HitTarget::Tab(0)));
        line.push(CellSpan::new("ef", st).with_target(HitTarget::Alerts));
        let merged = merge_adjacent(line);
        assert_eq!(merged.spans.len(), 2);
        assert_eq!(merged.spans[0].text, "abcd");
        assert_eq!(merged.spans[1].text, "ef");
        assert_eq!(merged.hit_at(0), Some(HitTarget::Tab(0)));
        assert_eq!(merged.hit_at(3), Some(HitTarget::Tab(0)));
        assert_eq!(merged.hit_at(4), Some(HitTarget::Alerts));
        assert_eq!(merged.hit_at(6), None);

        let left = CellLine::from(vec![
            CellSpan::plain(" smtop ").with_target(HitTarget::GpuRow(2)),
        ]);
        let right = CellLine::from(vec![
            CellSpan::plain("12:00:00").with_target(HitTarget::OpenGpu(5)),
        ]);
        let joined = left_right(left.clone(), right.clone(), 20);
        assert_eq!(joined.cell_width(), 20);
        assert_eq!(joined.plain_text(), " smtop      12:00:00");
        assert_eq!(joined.hit_at(2), Some(HitTarget::GpuRow(2)));
        assert_eq!(joined.hit_at(9), None);
        assert_eq!(joined.hit_at(15), Some(HitTarget::OpenGpu(5)));

        // Exact fit inserts no blank spacer span.
        let exact = left_right(left, right, 15);
        assert_eq!(exact.cell_width(), 15);
        assert_eq!(exact.spans.len(), 2);

        assert!(CellLine::blank(0).is_empty());
        let blank = CellLine::blank(4);
        assert_eq!(blank.cell_width(), 4);
        assert_eq!(CellSpan::blank_styled(3, st).cell_width(), 3);
    }

    #[test]
    fn word_wrap_wraps_words_and_truncates_oversized_tokens() {
        assert!(word_wrap("hello world", 0).is_empty());
        assert!(word_wrap("   ", 10).is_empty());
        let wrapped = word_wrap("All 8 job GPUs idle together every ~45 s", 16);
        assert_eq!(
            wrapped,
            vec!["All 8 job GPUs", "idle together", "every ~45 s"]
        );
        for row in &wrapped {
            assert!(cell_width(row) <= 16);
        }

        let long_token = word_wrap("supercalifragilistic ok", 8);
        assert_eq!(long_token, vec!["superca…", "ok"]);
    }

    #[test]
    fn title_fit_drops_highest_ranks_first_then_ellipsizes() {
        let title_st = Style::default()
            .fg(Color::White)
            .add_modifier(Modifier::BOLD);
        let dim_st = Style::default().fg(Color::Gray);
        let segs = vec![
            TitleSegment::keep("gpus", title_st),
            TitleSegment::keep("", title_st),
            TitleSegment::keep(" 1-4 of 8", title_st),
            TitleSegment::droppable(" · bars = now", dim_st, 4),
            TitleSegment::droppable(" · hint = last 10 s", dim_st, 3),
            TitleSegment::droppable(" · ◆ = differs", dim_st, 2),
        ];

        // Wide enough for everything.
        let full = title_fit(&segs, 80, title_st);
        assert_eq!(
            full.plain_text(),
            "gpus 1-4 of 8 · bars = now · hint = last 10 s · ◆ = differs"
        );

        // Drop rank 4 (" · bars = now", 13 cells) first: remaining is 46 cells.
        let drop_one = title_fit(&segs, 50, title_st);
        assert_eq!(
            drop_one.plain_text(),
            "gpus 1-4 of 8 · hint = last 10 s · ◆ = differs"
        );

        // Drop rank 4 and rank 3: remaining is "gpus 1-4 of 8 · ◆ = differs" (27 cells).
        let drop_two = title_fit(&segs, 30, title_st);
        assert_eq!(drop_two.plain_text(), "gpus 1-4 of 8 · ◆ = differs");

        // Drop all optional segments: remaining required is "gpus 1-4 of 8" (13 cells).
        let required_only = title_fit(&segs, 15, title_st);
        assert_eq!(required_only.plain_text(), "gpus 1-4 of 8");

        // Narrower than required segments: falls back to deliberate ellipsis.
        let tiny = title_fit(&segs, 8, title_st);
        assert_eq!(tiny.plain_text(), "gpus 1-…");
        assert_eq!(tiny.cell_width(), 8);

        assert!(title_fit(&segs, 0, title_st).is_empty());

        let metric_segs = vec![
            TitleSegment::keep("timeline ", title_st),
            TitleSegment::keep("SM active (m)", title_st).with_target(HitTarget::TimelineMetric(0)),
            TitleSegment::droppable(" Tensor", dim_st, 3).with_target(HitTarget::TimelineMetric(1)),
        ];
        let fitted_metrics = title_fit(&metric_segs, 40, title_st);
        assert_eq!(
            fitted_metrics.hit_at(10),
            Some(HitTarget::TimelineMetric(0))
        );
        assert_eq!(
            fitted_metrics.hit_at(24),
            Some(HitTarget::TimelineMetric(1))
        );
    }

    #[test]
    fn ratatui_line_conversion_preserves_spans_and_styles() {
        let st1 = Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD);
        let st2 = Style::default().fg(Color::Gray);
        let line = CellLine::from(vec![
            CellSpan::new("1", st1).with_target(HitTarget::TimelineMetric(0)),
            CellSpan::new(" overview", st2),
        ]);

        let borrowed: Line<'static> = Line::from(&line);
        assert_eq!(borrowed.spans.len(), 2);
        assert_eq!(borrowed.spans[0].content.as_ref(), "1");
        assert_eq!(borrowed.spans[0].style, st1);
        assert_eq!(borrowed.spans[1].content.as_ref(), " overview");
        assert_eq!(borrowed.spans[1].style, st2);

        let owned: Line<'static> = Line::from(line);
        assert_eq!(owned, borrowed);
    }
}
