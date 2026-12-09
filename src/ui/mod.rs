// src/ui/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Terminal `UI` palettes, cell-accurate text primitives and custom widgets.

pub mod palette;
pub mod panel;
pub mod text;
pub mod widgets;

pub use palette::{
    ColorDepth, ColorScheme, MetricHue, Palette, Tone, bar_color, graph_row_color, heat_cell_color,
    heat_color, metric_color, rgb_to_ansi256, tone_color,
};
pub use panel::{
    PanelOpts, PanelReport, ScrollThumb, VerticalOverflow, hjoin, hjoin_checked, panel_box,
    panel_box_checked,
};
pub use text::{
    CellLine, CellSpan, HitTarget, TitleSegment, cell_width, char_width, ellipsis, exact_span,
    fit_line, fit_line_checked, left_right, merge_adjacent, pad_left, pad_right, title_fit,
    word_wrap,
};
pub use widgets::{
    GraphSeries, braille_graph, braille_rows, bucket_pairs, graph_stack, heat_strip_spans,
    horizontal_bar, sparkline, styled_bar, time_axis_row, vertical_bar_column,
};
