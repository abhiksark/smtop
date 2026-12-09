// src/ui/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Terminal `UI` palettes, cell-accurate text primitives and custom widgets.

pub mod palette;
pub mod text;

pub use palette::{
    ColorDepth, ColorScheme, MetricHue, Palette, Tone, bar_color, graph_row_color, heat_cell_color,
    heat_color, metric_color, rgb_to_ansi256, tone_color,
};
pub use text::{
    CellLine, CellSpan, HitTarget, TitleSegment, cell_width, char_width, ellipsis, exact_span,
    fit_line, fit_line_checked, left_right, merge_adjacent, pad_left, pad_right, title_fit,
    word_wrap,
};
