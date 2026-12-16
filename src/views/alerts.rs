// src/views/alerts.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! `a` (`Alerts`) full-sentence alert list sorted `Bad` before `Warn`.

use std::borrow::Cow;

use ratatui::style::{Modifier, Style};

use crate::layout::{inner_height, inner_width, standard_view_bordered, window_start};
use crate::model::{Alert, AlertLevel};
use crate::ui::{
    CellLine, CellSpan, HitTarget, Palette, PanelOpts, ScrollThumb, TitleSegment, exact_span,
    word_wrap,
};
use crate::views::RenderCtx;

pub(super) fn alert_message<'a>(
    alert: &Alert,
    text: &'a str,
    pal: &Palette,
) -> (Cow<'a, str>, Style) {
    if !alert.active {
        return (
            Cow::Owned(format!("[cleared] {text}")),
            Style::new().fg(pal.dim),
        );
    }
    let fg = match alert.level {
        AlertLevel::Bad => pal.bad,
        AlertLevel::Warn => pal.warn,
    };
    (Cow::Borrowed(text), Style::new().fg(fg))
}

/// Renders the `a` (`Alerts`) full-sentence overlay view of `body_height` rows and `width` columns.
pub(crate) fn render_alerts(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    body_height: usize,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let bordered = standard_view_bordered(width, body_height);
    let iw = inner_width(width, bordered);
    let ih = inner_height(body_height, bordered);

    let text_style = Style::new().fg(pal.text);
    let dim_style = Style::new().fg(pal.dim);
    let ok_style = Style::new().fg(pal.ok);
    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);

    let alerts = ctx.model.alerts();
    let mut lines = Vec::new();
    let mut selected_rows = 0..0;

    if alerts.is_empty() {
        if iw > 0 {
            lines.push(CellLine::new(vec![exact_span(
                " Nothing unusual in the last minute.",
                iw,
                ok_style,
            )]));
        }
    } else if iw >= 4 {
        let wrap_w = iw.saturating_sub(4).max(1);
        let body_w = iw - 3;
        let sel_idx = ctx.state.selected_alert.min(alerts.len() - 1);
        for (alert_idx, alert) in alerts.iter().enumerate() {
            let is_sel = alert_idx == sel_idx;
            let (message, mut marker_style) = alert_message(alert, &alert.long_text, &pal);
            let wrapped = word_wrap(&message, wrap_w);
            let mut row_style = if is_sel {
                Style::new().fg(pal.bright).add_modifier(Modifier::BOLD)
            } else {
                text_style
            };
            if is_sel {
                selected_rows = lines.len()..lines.len() + wrapped.len();
                marker_style = marker_style.bg(pal.selected_bg);
                row_style = row_style.bg(pal.selected_bg);
            }
            let target = HitTarget::OpenGpu(alert.gpu_index);
            for (idx, row) in wrapped.into_iter().enumerate() {
                let prefix = if idx == 0 {
                    if is_sel {
                        "\u{25b8}\u{25b2} "
                    } else {
                        " \u{25b2} "
                    }
                } else {
                    "   "
                };
                lines.push(CellLine::new(vec![
                    CellSpan::new(prefix, marker_style).with_target(target),
                    exact_span(&row, body_w, row_style).with_target(target),
                ]));
            }
        }
    }

    let total = lines.len();
    // Keep the marker visible even when one alert is taller than the panel.
    let center = selected_rows.start + selected_rows.len() / 2;
    let start = window_start(total, ih, center).min(selected_rows.start);
    lines.push(CellLine::default());
    if iw > 0 {
        for wrapped in word_wrap(
            "Enter or click opens the alert's GPU. Esc goes back.",
            iw.saturating_sub(2).max(1),
        ) {
            lines.push(CellLine::new(vec![exact_span(
                &format!(" {wrapped}"),
                iw,
                dim_style,
            )]));
        }
    }

    let title = [
        TitleSegment::keep("alerts", title_bold),
        TitleSegment::keep(format!(" \u{b7} {}", alerts.len()), dim_style),
    ];
    let opts =
        PanelOpts::from_palette(&pal, bordered).with_scroll(ScrollThumb::new(start, ih, total));
    let end = (start + ih).min(lines.len());
    ctx.panel_box(&title, &lines[start..end], width, body_height, opts)
}
