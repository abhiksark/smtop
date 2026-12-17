// src/views/chrome.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Top header bar, alert strip, bottom key-hint footer, and too-small terminal notice.

use ratatui::style::{Modifier, Style};

use crate::layout::ViewId;
use crate::model::Model;
use crate::snapshot::DcgmStatus;
use crate::ui::{
    CellLine, CellSpan, HitTarget, Palette, cell_width, ellipsis, exact_span, left_right,
};
use crate::views::ViewState;
use crate::views::alerts::alert_message;
use crate::views::format::shorten_gpu_model;

const TABS: [(u8, &str, &str, ViewId); 4] = [
    (0, "1", "overview", ViewId::Overview),
    (1, "2", "timeline", ViewId::Timeline),
    (2, "3", "links", ViewId::Links),
    (3, "4", "procs", ViewId::Processes),
];

/// Renders the centered minimum-size notice for terminals smaller than `40 × 10`.
#[must_use]
pub fn render_too_small(width: usize, height: usize, pal: &Palette) -> Vec<CellLine> {
    let lead = if width >= 20 {
        "smtop needs at least"
    } else if width >= 12 {
        "minimum size"
    } else {
        "min size"
    };
    let messages = [
        lead.to_owned(),
        "40 \u{d7} 10".to_owned(),
        format!("now {width} \u{d7} {height}"),
    ];
    let top = height.saturating_sub(messages.len()) / 2;
    let dim_style = Style::new().fg(pal.dim);
    let warn_bold = Style::new().fg(pal.warn).add_modifier(Modifier::BOLD);

    let mut out = Vec::with_capacity(height);
    for row in 0..height {
        if let Some(msg_idx) = row.checked_sub(top)
            && let Some(msg) = messages.get(msg_idx)
        {
            let clipped = ellipsis(msg, width);
            let cw = cell_width(&clipped);
            let left_pad = width.saturating_sub(cw) / 2;
            let style = if msg_idx == 1 { warn_bold } else { dim_style };
            let mut spans = Vec::with_capacity(2);
            if left_pad > 0 {
                spans.push(CellSpan::blank(left_pad));
            }
            spans.push(CellSpan::new(clipped, style).with_clip_ok(true));
            out.push(CellLine::new(spans));
        } else {
            out.push(CellLine::blank(width));
        }
    }
    out
}

fn dcgm_status_forms(status: DcgmStatus, pal: &Palette) -> Vec<(&'static str, Style)> {
    let dim = Style::new().fg(pal.dim);
    let warn = Style::new().fg(pal.warn);
    let bad = Style::new().fg(pal.bad).add_modifier(Modifier::BOLD);
    match status {
        DcgmStatus::Connected => vec![
            ("DCGM \u{2713} \u{b7} holding GPU counters", dim),
            ("DCGM \u{2713}", dim),
        ],
        DcgmStatus::Demo => vec![("DCGM \u{2713}", dim)],
        DcgmStatus::ProfilingPaused => vec![
            ("DCGM \u{2713} \u{b7} profiling paused", warn),
            ("profiling paused", warn),
        ],
        DcgmStatus::ProfilingReleased => {
            vec![
                ("DCGM \u{2713} \u{b7} counters released", warn),
                ("counters released", warn),
            ]
        }
        DcgmStatus::Reconnecting => vec![("DCGM \u{2717} reconnecting", bad)],
    }
}

fn build_node_candidates(model: &Model, pal: &Palette) -> Vec<Vec<CellSpan>> {
    let dim = Style::new().fg(pal.dim);
    let snap = model.latest_snapshot();
    let host = snap.map_or("", |s| s.hostname.trim());
    let dcgm = snap.map_or(DcgmStatus::Demo, |s| s.dcgm);
    let gpu_count = model.gpus().len();
    let raw_model = model.gpus().first().map_or("", |g| g.latest.name.as_str());
    let (medium_model, short_model) = shorten_gpu_model(raw_model);

    let mut candidates: Vec<Vec<CellSpan>> = Vec::new();
    let status_forms = dcgm_status_forms(dcgm, pal);

    if !host.is_empty() && gpu_count > 0 {
        for &(status_txt, status_style) in &status_forms {
            candidates.push(vec![
                CellSpan::new(
                    format!(" {host} \u{b7} {gpu_count}\u{d7} {medium_model} \u{b7} "),
                    dim,
                ),
                CellSpan::new(format!("{status_txt} "), status_style),
            ]);
        }
        candidates.push(vec![CellSpan::new(
            format!(" {host} \u{b7} {gpu_count}\u{d7} {short_model} "),
            dim,
        )]);
        candidates.push(vec![CellSpan::new(format!(" {host} "), dim)]);
    } else if gpu_count > 0 {
        for &(status_txt, status_style) in &status_forms {
            candidates.push(vec![
                CellSpan::new(format!(" {gpu_count}\u{d7} {medium_model} \u{b7} "), dim),
                CellSpan::new(format!("{status_txt} "), status_style),
            ]);
        }
        candidates.push(vec![CellSpan::new(
            format!(" {gpu_count}\u{d7} {short_model} "),
            dim,
        )]);
    } else if !host.is_empty() {
        for &(status_txt, status_style) in &status_forms {
            candidates.push(vec![
                CellSpan::new(format!(" {host} \u{b7} "), dim),
                CellSpan::new(format!("{status_txt} "), status_style),
            ]);
        }
        candidates.push(vec![CellSpan::new(format!(" {host} "), dim)]);
    }

    candidates.push(Vec::new());
    candidates
}

fn build_left_header(tab_form: u8, shown_tab: ViewId, crumb: &str, pal: &Palette) -> CellLine {
    let badge_style = Style::new()
        .fg(pal.bright)
        .bg(pal.badge_bg)
        .add_modifier(Modifier::BOLD);
    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);
    let active_tab_bg = pal.depth.rgb(0x21, 0x26, 0x2d);
    let active_label_style = Style::new()
        .fg(pal.bright)
        .bg(active_tab_bg)
        .add_modifier(Modifier::BOLD);
    let inactive_label_style = Style::new().fg(pal.dim);
    let crumb_style = Style::new().fg(pal.bright).add_modifier(Modifier::BOLD);

    let mut spans = Vec::with_capacity(16);
    spans.push(CellSpan::new(" smtop ", badge_style));
    spans.push(CellSpan::plain(" "));

    for (idx, key_txt, full_name, view_id) in TABS {
        let on = shown_tab == view_id;
        let label = match tab_form {
            0 => full_name,
            1 => &full_name[..4],
            _ if on => &full_name[..4],
            _ => "",
        };
        let target = HitTarget::Tab(idx);
        spans.push(CellSpan::new(key_txt, accent_bold).with_target(target));
        if !label.is_empty() {
            let st = if on {
                active_label_style
            } else {
                inactive_label_style
            };
            spans.push(CellSpan::new(format!(" {label}"), st).with_target(target));
        }
        spans.push(CellSpan::plain(if tab_form == 2 { " " } else { "  " }));
    }

    if !crumb.is_empty() {
        spans.push(CellSpan::new(format!("{crumb} "), crumb_style));
    }

    CellLine::new(spans)
}

/// Renders the top application header bar at `width` terminal cells.
#[must_use]
pub fn render_header(
    model: &Model,
    state: &ViewState,
    selected_gpu: u32,
    width: usize,
    pal: &Palette,
) -> CellLine {
    let shown_tab = state.active_tab();
    let crumb = match state.view {
        ViewId::Detail => format!("\u{203a} gpu {selected_gpu}"),
        ViewId::Why => format!("\u{203a} why: gpu {selected_gpu}"),
        ViewId::Alerts => "\u{203a} alerts".to_owned(),
        ViewId::Overview | ViewId::Timeline | ViewId::Links | ViewId::Processes => String::new(),
    };

    let nodes = build_node_candidates(model, pal);
    let clock_forms: Vec<String> = if state.clock.trim().is_empty() {
        vec![String::new()]
    } else {
        vec![format!(" {} ", state.clock.trim()), String::new()]
    };
    let paused_forms: &[&str] = if state.paused {
        &["\u{2016} paused ", "\u{2016} ", ""]
    } else {
        &[""]
    };
    let paused_style = Style::new().fg(pal.warn).add_modifier(Modifier::BOLD);
    let clock_style = Style::new().fg(pal.text);

    for &paused_txt in paused_forms {
        for tab_form in [0_u8, 1, 2] {
            let left = build_left_header(tab_form, shown_tab, &crumb, pal);
            let lw = left.cell_width();
            if lw > width {
                continue;
            }
            for node_spans in &nodes {
                for ck in &clock_forms {
                    let mut right_spans = Vec::with_capacity(node_spans.len() + 2);
                    if !paused_txt.is_empty() {
                        right_spans.push(CellSpan::new(paused_txt, paused_style));
                    }
                    right_spans.extend(node_spans.iter().cloned());
                    if !ck.is_empty() {
                        right_spans.push(CellSpan::new(ck.clone(), clock_style));
                    }
                    let right = CellLine::new(right_spans);
                    if lw + right.cell_width() <= width {
                        return left_right(left, right, width);
                    }
                }
            }
        }
    }

    let badge_style = Style::new()
        .fg(pal.bright)
        .bg(pal.badge_bg)
        .add_modifier(Modifier::BOLD);
    let crumb_style = Style::new().fg(pal.bright).add_modifier(Modifier::BOLD);
    let mut fallback = vec![CellSpan::new(" smtop ", badge_style).with_clip_ok(true)];
    if !crumb.is_empty() {
        fallback.push(CellSpan::new(format!(" {crumb}"), crumb_style).with_clip_ok(true));
    }
    CellLine::new(fallback)
}

/// Renders the single-row alert strip below the header, including recently cleared alerts.
#[must_use]
pub fn render_alert_line(model: &Model, width: usize, pal: &Palette) -> CellLine {
    let alerts = model.alerts();
    if alerts.is_empty() {
        return CellLine::new(vec![exact_span(
            " \u{2713} nothing unusual in the last minute",
            width,
            Style::new().fg(pal.ok),
        )]);
    }

    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);
    let dim_style = Style::new().fg(pal.dim);

    let mut hidden_cleared = 0;
    for k in (1..=alerts.len()).rev() {
        for use_short in [false, true] {
            let mut spans = Vec::with_capacity(1 + k * 2 + 2);
            spans.push(CellSpan::plain(" "));
            for alert in &alerts[..k] {
                let msg = if use_short {
                    &alert.short_text
                } else {
                    &alert.text
                };
                let (msg, style) = alert_message(alert, msg, pal);
                spans.push(
                    CellSpan::new(format!("\u{25b2} {msg}"), style)
                        .with_target(HitTarget::OpenGpu(alert.gpu_index)),
                );
                spans.push(CellSpan::plain("  "));
            }
            if k < alerts.len() {
                let rem = alerts.len() - k;
                spans.push(
                    CellSpan::new(format!("+{rem} more"), accent_bold)
                        .with_target(HitTarget::Alerts),
                );
                if hidden_cleared > 0 {
                    spans.push(
                        CellSpan::new(format!(", {hidden_cleared} cleared"), dim_style)
                            .with_target(HitTarget::Alerts),
                    );
                }
                spans.push(CellSpan::new(" (a)", dim_style));
            }
            let candidate = CellLine::new(spans);
            if candidate.cell_width() <= width {
                return candidate;
            }
        }
        hidden_cleared += usize::from(!alerts[k - 1].active);
    }

    let total = alerts.len();
    let warn = Style::new().fg(pal.warn);
    let (summary, style) = if hidden_cleared == total {
        (format!(" \u{25b2} {total} cleared"), dim_style)
    } else if hidden_cleared > 0 {
        (
            format!(" \u{25b2} {total} alerts, {hidden_cleared} cleared"),
            warn,
        )
    } else if total == 1 {
        (" \u{25b2} 1 alert".to_owned(), warn)
    } else {
        (format!(" \u{25b2} {total} alerts"), warn)
    };
    CellLine::new(vec![
        CellSpan::new(summary, style)
            .with_target(HitTarget::Alerts)
            .with_clip_ok(true),
        CellSpan::new(" (a)", dim_style).with_clip_ok(true),
    ])
}

/// Renders the bottom key-hint footer bar at `width` terminal cells.
#[must_use]
pub fn render_footer(width: usize, pal: &Palette) -> CellLine {
    const FORMS: &[&[(&str, &str)]] = &[
        &[
            ("1-4", "views"),
            ("\u{2191}\u{2193}", "gpu"),
            ("\u{21b5}", "detail"),
            ("esc", "back"),
            ("?", "why"),
            ("a", "alerts"),
            ("m", "metric"),
            ("e", "media"),
            ("c", "color"),
            ("p", "counters"),
            ("\u{2423}", "pause"),
            ("q", "quit"),
        ],
        &[
            ("1-4", "views"),
            ("\u{2191}\u{2193}", "gpu"),
            ("\u{21b5}", "detail"),
            ("esc", "back"),
            ("?", "why"),
            ("a", "alerts"),
            ("m", "metric"),
            ("\u{2423}", "pause"),
            ("q", "quit"),
        ],
        &[
            ("1-4", ""),
            ("\u{2191}\u{2193}", ""),
            ("\u{21b5}", "detail"),
            ("esc", "back"),
            ("?", "why"),
            ("a", "alerts"),
            ("q", "quit"),
        ],
        &[("\u{21b5}", "detail"), ("?", "why"), ("esc", "back")],
    ];

    let key_style = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);
    let dim_style = Style::new().fg(pal.dim);

    for form in FORMS {
        let mut spans = Vec::with_capacity(1 + form.len() * 2);
        spans.push(CellSpan::plain(" "));
        for &(key_txt, desc) in *form {
            spans.push(CellSpan::new(key_txt, key_style));
            let suffix = if desc.is_empty() {
                "  ".to_owned()
            } else {
                format!(" {desc}  ")
            };
            spans.push(CellSpan::new(suffix, dim_style));
        }
        let line = CellLine::new(spans);
        if line.cell_width() <= width {
            return line;
        }
    }

    CellLine::new(vec![
        CellSpan::plain(" ").with_clip_ok(true),
        CellSpan::new("?", key_style).with_clip_ok(true),
        CellSpan::new(" why", dim_style).with_clip_ok(true),
    ])
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::time::{Duration, SystemTime};

    use super::*;
    use crate::snapshot::{DcgmStatus, GpuSample, Health, Reading, Snapshot};
    use crate::ui::fit_line_checked;

    const GIB: u64 = 1 << 30;

    fn model_with_status(dcgm: DcgmStatus, hostname: &str, gpus: usize, alerts_on: bool) -> Model {
        let mut m = Model::new();
        let samples: Vec<GpuSample> = (0..gpus)
            .map(|i| GpuSample {
                index: u32::try_from(i).unwrap(),
                uuid: format!("GPU-{i}"),
                name: "NVIDIA H100 80GB HBM3".to_owned(),
                fb_total_bytes: Reading::Value(80 * GIB),
                fb_used_bytes: Reading::Value(if alerts_on { 79 * GIB } else { 40 * GIB }),
                health: Health {
                    ecc_dbe_total: Reading::Value(u64::from(alerts_on && gpus > 1 && i == 0)),
                    ..Health::default()
                },
                ..GpuSample::default()
            })
            .collect();
        m.ingest(Snapshot {
            taken_at: SystemTime::UNIX_EPOCH + Duration::from_secs(10),
            dcgm,
            hostname: hostname.to_owned(),
            gpus: samples,
            ..Snapshot::default()
        });
        m
    }

    #[test]
    fn too_small_fills_every_tiny_dimension_with_zero_cuts() {
        let pal = Palette::default();
        for w in [0, 1, 5, 12, 20, 39] {
            for h in [0, 1, 2, 4, 9] {
                let raw = render_too_small(w, h, &pal);
                assert_eq!(raw.len(), h);
                for line in &raw {
                    let (fitted, cuts) = fit_line_checked(line, w);
                    assert!(cuts.is_empty(), "w={w} h={h} cuts={cuts:?}");
                    assert_eq!(fitted.cell_width(), w);
                }
            }
        }
        let msg = render_too_small(30, 8, &pal);
        let text: String = msg
            .iter()
            .map(|l| fit_line_checked(l, 30).0.plain_text())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("smtop needs at least"));
        assert!(text.contains("40 × 10"));
        assert!(text.contains("now 30 × 8"));

        let narrow_15 = render_too_small(15, 4, &pal)
            .iter()
            .map(|l| fit_line_checked(l, 15).0.plain_text())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!narrow_15.contains('\u{2026}'), "{narrow_15}");
        assert!(narrow_15.contains("minimum size"), "{narrow_15}");
        assert!(narrow_15.contains("40 × 10"), "{narrow_15}");
        assert!(narrow_15.contains("now 15 × 4"), "{narrow_15}");

        let narrow_10 = render_too_small(10, 4, &pal)
            .iter()
            .map(|l| fit_line_checked(l, 10).0.plain_text())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(narrow_10.contains("min size"), "{narrow_10}");
    }

    #[test]
    fn header_cascades_across_widths_statuses_breadcrumbs_and_pause() {
        let pal = Palette::default();
        for status in [
            DcgmStatus::Connected,
            DcgmStatus::Demo,
            DcgmStatus::ProfilingPaused,
            DcgmStatus::ProfilingReleased,
            DcgmStatus::Reconnecting,
        ] {
            let m = model_with_status(status, "node-a17", 8, false);
            let mut st = ViewState {
                clock: "12:34:56".to_owned(),
                paused: true,
                ..ViewState::default()
            };
            for view in [
                ViewId::Overview,
                ViewId::Timeline,
                ViewId::Detail,
                ViewId::Why,
                ViewId::Alerts,
            ] {
                st.view = view;
                for w in [12, 40, 55, 75, 95, 125, 160] {
                    let line = render_header(&m, &st, 5, w, &pal);
                    let (fitted, cuts) = fit_line_checked(&line, w);
                    assert!(cuts.is_empty(), "status={status:?} view={view:?} w={w}");
                    assert_eq!(fitted.cell_width(), w);
                }
            }
        }

        // Verify Connected status text at wide width and tab hit target.
        let m_conn = model_with_status(DcgmStatus::Connected, "node-a17", 8, false);
        let st = ViewState {
            clock: "12:34:56".to_owned(),
            ..ViewState::default()
        };
        let wide = fit_line_checked(&render_header(&m_conn, &st, 0, 140, &pal), 140).0;
        assert!(wide.plain_text().contains("holding GPU counters"));
        assert_eq!(wide.hit_at(8), Some(HitTarget::Tab(0)));

        // Medium widths (105 cols, or 120 cols with a breadcrumb) retain released/paused text.
        let m_rel = model_with_status(DcgmStatus::ProfilingReleased, "node-gpu-008", 8, false);
        let med_rel = fit_line_checked(&render_header(&m_rel, &st, 0, 105, &pal), 105).0;
        assert!(
            med_rel.plain_text().contains("counters released"),
            "{}",
            med_rel.plain_text()
        );
        let m_pau = model_with_status(DcgmStatus::ProfilingPaused, "node-gpu-008", 8, false);
        let med_pau = fit_line_checked(&render_header(&m_pau, &st, 0, 105, &pal), 105).0;
        assert!(
            med_pau.plain_text().contains("profiling paused"),
            "{}",
            med_pau.plain_text()
        );

        // Empty hostname and 0-GPU snapshots degrade cleanly.
        let m_host_only = model_with_status(DcgmStatus::Connected, "node-empty", 0, false);
        let m_gpu_only = model_with_status(DcgmStatus::Demo, "", 2, false);
        let mut no_clock = ViewState {
            clock: String::new(),
            ..ViewState::default()
        };
        assert!(
            fit_line_checked(&render_header(&m_host_only, &no_clock, 0, 80, &pal), 80)
                .1
                .is_empty()
        );
        no_clock.paused = false;
        assert!(
            fit_line_checked(&render_header(&m_gpu_only, &no_clock, 0, 80, &pal), 80)
                .1
                .is_empty()
        );
    }

    #[test]
    fn alert_line_accounts_for_all_alerts_at_every_width() {
        let pal = Palette::default();
        let clean = model_with_status(DcgmStatus::Demo, "n", 2, false);
        let ok_line = render_alert_line(&clean, 60, &pal);
        assert!(ok_line.plain_text().contains("nothing unusual"));

        let many = model_with_status(DcgmStatus::Demo, "n", 8, true);
        let total = many.alerts().len();
        assert!(total >= 8);
        for w in [18, 30, 40, 55, 80, 120, 220] {
            let line = render_alert_line(&many, w, &pal);
            let (fitted, cuts) = fit_line_checked(&line, w);
            assert!(cuts.is_empty(), "w={w} cuts={cuts:?}");
            assert_eq!(fitted.cell_width(), w);
        }

        // Single alert collapsing at ultra-narrow width uses singular "1 alert".
        let single = model_with_status(DcgmStatus::Demo, "n", 1, true);
        assert_eq!(single.alerts().len(), 1);
        let tiny_single = render_alert_line(&single, 12, &pal);
        assert!(tiny_single.plain_text().contains("1 alert"));
    }

    #[test]
    fn retained_alerts_are_labeled_in_the_strip_and_the_list() {
        let mut model = model_with_status(DcgmStatus::Demo, "n", 1, true);
        let state = ViewState {
            view: ViewId::Alerts,
            ..ViewState::default()
        };
        let active = crate::views::render_screen(&model, &state, 80, 24);
        assert!(!active.lines[1].plain_text().contains("cleared"));
        assert!(!active.lines[3].plain_text().contains("cleared"));
        let mut next = model.latest_snapshot().unwrap().clone();
        next.taken_at += Duration::from_secs(1);
        next.gpus[0].fb_used_bytes = Reading::Value(8 * GIB);
        model.ingest(next);
        assert!(!model.alerts()[0].active);
        for width in [40, 80] {
            let frame = crate::views::render_screen(&model, &state, width, 24);
            for row in [1, 3] {
                assert!(frame.lines[row].plain_text().contains("cleared"));
                assert_eq!(frame.lines[row].hit_at(4), Some(HitTarget::OpenGpu(0)));
            }
        }
        let collapsed = render_alert_line(&model, 12, &Palette::default());
        assert!(
            fit_line_checked(&collapsed, 12)
                .0
                .plain_text()
                .contains("cleared")
        );

        let mut mixed = model_with_status(DcgmStatus::Demo, "n", 2, true);
        let mut next = mixed.latest_snapshot().unwrap().clone();
        next.taken_at += Duration::from_secs(1);
        next.gpus[1].fb_used_bytes = Reading::Value(8 * GIB);
        mixed.ingest(next);
        let narrow = render_alert_line(&mixed, 40, &Palette::default());
        assert!(narrow.plain_text().contains("1 cleared"));
    }

    #[test]
    fn footer_steps_down_from_full_to_minimal_with_zero_cuts() {
        let pal = Palette::default();
        let full = render_footer(120, &pal).plain_text();
        assert!(
            full.contains("counters")
                && full.contains("color")
                && full.contains("media")
                && full.contains("quit")
        );

        let compact = render_footer(40, &pal).plain_text();
        assert!(compact.contains("detail") && compact.contains("why") && compact.contains("back"));

        let minimal = render_footer(10, &pal);
        assert!(minimal.plain_text().contains("? why"));
        assert!(fit_line_checked(&minimal, 4).1.is_empty());
    }
}
