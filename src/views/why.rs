// src/views/why.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! `?` (`Why`) explanation screen: winning hint, rule reason, 10-second counter medians,
//! ordered rule table, and `Nsight` / profiling counter guidance.

use ratatui::style::{Modifier, Style};

use crate::layout::{inner_width, standard_view_bordered};
use crate::model::WhyReport;
use crate::ui::{CellLine, CellSpan, PanelOpts, TitleSegment, cell_width, exact_span, word_wrap};
use crate::views::RenderCtx;
use crate::views::format::{hint_tone_to_ui, round_pct_f32};

fn fmt_opt_pct(val: Option<f32>) -> String {
    val.map_or_else(
        || "\u{2013}".to_owned(),
        |v| format!("{}%", round_pct_f32(v)),
    )
}

fn format_evidence_line(report: &WhyReport, has_nvlink: bool) -> String {
    let ev = &report.evidence;
    let m = &ev.medians;
    let clk = match (ev.sm_clock_mhz, ev.sm_max_clock_mhz) {
        (Some(c), Some(max)) => format!("{c}/{max} MHz"),
        (Some(c), None) => format!("{c} MHz"),
        _ => "\u{2013}".to_owned(),
    };
    let pwr = match (ev.power_w, ev.power_limit_w) {
        (Some(p), Some(lim)) => format!("{p:.0}/{lim:.0} W"),
        (Some(p), None) => format!("{p:.0} W"),
        _ => "\u{2013}".to_owned(),
    };

    if report.profiling_available {
        let mut parts = vec![
            format!("SM active {}", fmt_opt_pct(m.sm_active)),
            format!("occupancy {}", fmt_opt_pct(m.sm_occupancy)),
            format!("tensor {}", fmt_opt_pct(m.tensor_active)),
            format!("HBM bw {}", fmt_opt_pct(m.dram_active)),
        ];
        if has_nvlink {
            parts.push(format!("NVLink {}", fmt_opt_pct(m.nvlink_util)));
        }
        parts.push(format!("SM clock {clk}"));
        parts.push(format!("power {pwr}"));
        format!("Evidence: {}", parts.join(" \u{b7} "))
    } else {
        format!(
            "Evidence: GPU util {} \u{b7} SM clock {clk} \u{b7} power {pwr} \u{b7} profiling counters unavailable",
            fmt_opt_pct(m.gpu_util)
        )
    }
}

fn push_paragraph(lines: &mut Vec<CellLine>, text: &str, iw: usize, style: Style) {
    if iw == 0 {
        return;
    }
    let wrap_w = iw.saturating_sub(2).max(1);
    for wrapped in word_wrap(text, wrap_w) {
        lines.push(CellLine::new(vec![exact_span(
            &format!(" {wrapped}"),
            iw,
            style,
        )]));
    }
}

/// Renders the `?` (`Why`) bottleneck explanation view of `body_height` rows and `width` columns.
pub(crate) fn render_why(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    body_height: usize,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let bordered = standard_view_bordered(width, body_height);
    let iw = inner_width(width, bordered);

    let text_style = Style::new().fg(pal.text);
    let bright_style = Style::new().fg(pal.bright);
    let dim_style = Style::new().fg(pal.dim);
    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);
    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);

    let mut lines = Vec::new();

    if let Some((_, gpu)) = ctx.selected_gpu_state() {
        let report = &gpu.why;
        let hint_fg = pal.tone(hint_tone_to_ui(report.hint.tone));
        let hint_bold = Style::new().fg(hint_fg).add_modifier(Modifier::BOLD);
        let prefix = format!(" Hint for GPU {}: ", report.gpu_index);
        let pw = cell_width(&prefix);
        if pw < iw {
            lines.push(CellLine::new(vec![
                CellSpan::new(prefix, text_style),
                exact_span(report.hint.label, iw - pw, hint_bold),
            ]));
        } else if iw > 0 {
            lines.push(CellLine::new(vec![exact_span(
                &format!("{prefix}{}", report.hint.label),
                iw,
                hint_bold,
            )]));
        }

        push_paragraph(&mut lines, &report.because, iw, bright_style);
        let evidence_txt = format_evidence_line(report, ctx.model.has_nvlink());
        push_paragraph(&mut lines, &evidence_txt, iw, text_style);
        if let Some(peer_note) = &report.peer_note {
            let peer_style = if report.peer_warn {
                Style::new().fg(pal.warn)
            } else {
                text_style
            };
            push_paragraph(&mut lines, peer_note, iw, peer_style);
        }
        push_paragraph(
            &mut lines,
            "Taken from the median of the last 10 s, so it does not flicker.",
            iw,
            dim_style,
        );

        lines.push(CellLine::default());
        push_paragraph(
            &mut lines,
            "Rules, checked top to bottom. The first match wins.",
            iw,
            dim_style,
        );

        let label_w = 15.min(iw.saturating_sub(3));
        let desc_w = iw.saturating_sub(3 + label_w);
        for rule in &report.rules {
            let marker = if rule.matched { " \u{25b8} " } else { "   " };
            let lbl_style = if rule.matched {
                let rfg = pal.tone(hint_tone_to_ui(rule.tone));
                Style::new().fg(rfg).add_modifier(Modifier::BOLD)
            } else {
                dim_style
            };
            let desc_style = if rule.matched {
                bright_style
            } else {
                dim_style
            };
            if iw >= 4 {
                lines.push(CellLine::new(vec![
                    CellSpan::new(marker, accent_bold),
                    exact_span(rule.label, label_w, lbl_style),
                    exact_span(rule.description, desc_w, desc_style),
                ]));
            }
        }

        lines.push(CellLine::default());
        push_paragraph(
            &mut lines,
            "Hints are guesses from hardware counters. The numbers behind them are always on the same row. For a real answer about your kernels, the next step is an Nsight Systems trace. Its GPU-metrics option needs the same counters, so press p (or run dcgmi profile --pause) first.",
            iw,
            dim_style,
        );
    } else if iw > 0 {
        lines.push(CellLine::new(vec![exact_span(
            " No GPU selected.",
            iw,
            dim_style,
        )]));
    }

    let opts = PanelOpts::from_palette(&pal, bordered).with_vertical_clip(true);
    ctx.panel_box(
        &[TitleSegment::keep("why this hint", title_bold)],
        &lines,
        width,
        body_height,
        opts,
    )
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::time::{Duration, SystemTime};

    use super::*;
    use crate::model::Model;
    use crate::snapshot::{
        DcgmStatus, GpuProcess, GpuSample, HostSample, ProcInfo, ProcessList, Profiling, Reading,
        Snapshot,
    };
    use crate::views::ViewState;

    #[test]
    fn render_why_displays_peer_straggler_and_spin_wait_context() {
        let mut model = Model::new();
        let spin_prof = Profiling {
            sm_active: Reading::Value(0.12),
            sm_occupancy: Reading::Value(0.03),
            tensor: Reading::Value(0.0),
            dram: Reading::Value(0.0),
            fp32: Reading::Value(0.0),
            ..Profiling::default()
        };
        let gpus: Vec<GpuSample> = (0..3_u32)
            .map(|i| GpuSample {
                index: i,
                uuid: format!("GPU-{i}"),
                name: "NVIDIA H100 80GB HBM3".to_owned(),
                nvml_visible: true,
                prof: spin_prof,
                pcie_tx_bytes_per_s: Reading::Value(0.0),
                pcie_rx_bytes_per_s: Reading::Value(0.0),
                ..GpuSample::default()
            })
            .collect();
        let procs = vec![
            ProcInfo {
                pid: 10,
                ppid: 1,
                comm: "torchrun".to_owned(),
                cmdline: Some("torchrun train.py".to_owned()),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 11,
                ppid: 10,
                comm: "python".to_owned(),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 12,
                ppid: 10,
                comm: "python".to_owned(),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 13,
                ppid: 10,
                comm: "python".to_owned(),
                ..ProcInfo::default()
            },
        ];
        let listed = ProcessList::Listed(
            (0..3_u32)
                .map(|i| GpuProcess {
                    pid: 11 + i,
                    gpu_uuid: format!("GPU-{i}"),
                    gpu_instance: None,
                    used_bytes: Some(10 << 30),
                    share: None,
                    ..Default::default()
                })
                .collect(),
        );
        model.ingest(Snapshot {
            taken_at: SystemTime::UNIX_EPOCH + Duration::from_secs(10),
            dcgm: DcgmStatus::Connected,
            hostname: "node-01".to_owned(),
            gpus,
            processes: listed,
            host: HostSample {
                procs,
                ..HostSample::default()
            },
        });

        let st = ViewState::default();
        let mut ctx = RenderCtx::new(&model, &st);
        let rendered = render_why(&mut ctx, 110, 28)
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(rendered.contains("spin-wait"), "{rendered}");
        assert!(rendered.contains("Peers:"), "{rendered}");
    }
}
