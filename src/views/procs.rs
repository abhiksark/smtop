// src/views/procs.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Processes screen: `GPU` job trees, dataloader worker summaries, `NVML` degradation
//! notices, and the driver `GPU%*` vs `SM` active explanatory footnote.

use std::fmt::Write as _;

use ratatui::style::{Modifier, Style};

use crate::layout::{
    FittedColumn, ProcCol, allocate_processes, fit_columns, inner_height, inner_width,
    processes_columns_with_media, standard_view_bordered, window_start,
};
use crate::model::jobs::format_gpu_list;
use crate::model::{Job, JobRank};
use crate::snapshot::{ProcInfo, ProcessList};
use crate::ui::{
    CellLine, CellSpan, HitTarget, Palette, PanelOpts, ScrollThumb, TitleSegment, cell_width,
    ellipsis, exact_span, pad_right, word_wrap,
};
use crate::views::RenderCtx;
use crate::views::format::{format_bytes_parts, number_unit_padded, round_pct_f32};

enum ValueField {
    Empty,
    Text(String),
    NumberUnit(String, &'static str),
}

struct ProcEntry {
    pid: String,
    user: String,
    container: String,
    gpu_label: String,
    gpus: Vec<u32>,
    mem: ValueField,
    gpu_share: ValueField,
    enc_share: ValueField,
    dec_share: ValueField,
    cpu: String,
    rss: ValueField,
    command: String,
    rank_suffix: String,
    dim_row: bool,
}

enum ProcRow {
    Notice { text: String, gpus: Vec<u32> },
    Entry(Box<ProcEntry>),
}

impl ProcRow {
    fn gpus(&self) -> &[u32] {
        match self {
            Self::Notice { gpus, .. } => gpus,
            Self::Entry(entry) => &entry.gpus,
        }
    }
}

fn proc_command_text(proc_info: Option<&ProcInfo>, fallback: &str) -> String {
    let Some(p) = proc_info else {
        return fallback.to_owned();
    };
    if let Some(cmd) = p
        .cmdline
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return cmd.to_owned();
    }
    let comm = p.comm.trim();
    if comm.is_empty() {
        fallback.to_owned()
    } else {
        comm.to_owned()
    }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn fmt_cpu_pct(cores: f32) -> String {
    if !cores.is_finite() {
        return "0".to_owned();
    }
    ((cores.max(0.0) * 100.0).round() as u32).to_string()
}

fn push_job_rows(job: &Job, out: &mut Vec<ProcRow>) {
    let multi_rank = job.ranks.len() > 1;
    if !job.root_holds_gpu {
        let user = job.user.as_deref().unwrap_or("?").to_owned();
        let container = job.container.as_deref().unwrap_or("-").to_owned();
        let cpu = job
            .root_proc
            .as_ref()
            .map_or_else(|| "?".to_owned(), |p| fmt_cpu_pct(p.cpu_cores));
        let rss = job.root_proc.as_ref().map_or_else(
            || ValueField::Text("?".to_owned()),
            |p| {
                p.rss_bytes.map_or_else(
                    || ValueField::Text("?".to_owned()),
                    |b| {
                        let (n, u) = format_bytes_parts(b);
                        ValueField::NumberUnit(n, u)
                    },
                )
            },
        );
        let command = proc_command_text(job.root_proc.as_ref(), &job.name);

        out.push(ProcRow::Entry(Box::new(ProcEntry {
            pid: job.root_pid.to_string(),
            user,
            container,
            gpu_label: "-".to_owned(),
            gpus: Vec::new(),
            mem: ValueField::Text("-".to_owned()),
            gpu_share: ValueField::Text("-".to_owned()),
            enc_share: ValueField::Text("-".to_owned()),
            dec_share: ValueField::Text("-".to_owned()),
            cpu,
            rss,
            command,
            rank_suffix: String::new(),
            dim_row: false,
        })));
    }

    for (idx, rank) in job.ranks.iter().enumerate() {
        push_rank_row(job, rank, idx, multi_rank, out);
    }

    if job.workers.count > 0 {
        let (rss_n, rss_u) = format_bytes_parts(job.workers.rss_bytes);
        let cmd = if job.workers.count == 1 {
            "  + 1 dataloader worker".to_owned()
        } else {
            format!("  + {} dataloader workers", job.workers.count)
        };
        out.push(ProcRow::Entry(Box::new(ProcEntry {
            pid: String::new(),
            user: String::new(),
            container: String::new(),
            gpu_label: String::new(),
            gpus: Vec::new(),
            mem: ValueField::Empty,
            gpu_share: ValueField::Empty,
            enc_share: ValueField::Empty,
            dec_share: ValueField::Empty,
            cpu: fmt_cpu_pct(job.workers.cpu_cores),
            rss: ValueField::NumberUnit(rss_n, rss_u),
            command: cmd,
            rank_suffix: String::new(),
            dim_row: true,
        })));
    }
}

fn push_rank_row(job: &Job, rank: &JobRank, idx: usize, multi_rank: bool, out: &mut Vec<ProcRow>) {
    let under_tree = !job.root_holds_gpu || (multi_rank && rank.pid != job.root_pid);
    let prefix = if !under_tree {
        ""
    } else if idx + 1 < job.ranks.len() {
        "\u{251c} "
    } else {
        "\u{2514} "
    };

    let base_cmd = proc_command_text(rank.proc_info.as_ref(), "?");
    let rank_suffix = if multi_rank {
        let rk = rank
            .local_rank
            .unwrap_or_else(|| u32::try_from(idx).unwrap_or(0));
        format!(" (rank {rk})")
    } else {
        String::new()
    };
    let command = format!("{prefix}{base_cmd}");

    let user = rank
        .proc_info
        .as_ref()
        .and_then(|p| p.user.as_deref())
        .unwrap_or("?")
        .to_owned();
    let container = rank
        .proc_info
        .as_ref()
        .and_then(|p| p.container.as_deref())
        .unwrap_or("-")
        .to_owned();

    let gpu_label = if rank.usages.len() == 1
        && let Some(inst) = rank.usages[0].gpu_instance
    {
        format!("{}/{inst}", rank.usages[0].gpu_index)
    } else if rank.gpus.is_empty() {
        "-".to_owned()
    } else {
        format_gpu_list(&rank.gpus)
    };

    let mem = if rank.usages.iter().any(|u| u.used_bytes.is_some()) {
        let (n, u) = format_bytes_parts(rank.gpu_mem_bytes);
        ValueField::NumberUnit(n, u)
    } else {
        ValueField::Text("\u{2013}".to_owned())
    };

    let gpu_share = rank.mean_share.map_or_else(
        || ValueField::Text("\u{2013}".to_owned()),
        |s| ValueField::NumberUnit(round_pct_f32(s).to_string(), "%"),
    );
    let enc_share = rank.mean_enc_share.map_or_else(
        || ValueField::Text("\u{2013}".to_owned()),
        |s| ValueField::NumberUnit(round_pct_f32(s).to_string(), "%"),
    );
    let dec_share = rank.mean_dec_share.map_or_else(
        || ValueField::Text("\u{2013}".to_owned()),
        |s| ValueField::NumberUnit(round_pct_f32(s).to_string(), "%"),
    );

    let cpu = rank
        .proc_info
        .as_ref()
        .map_or_else(|| "?".to_owned(), |p| fmt_cpu_pct(p.cpu_cores));

    let rss = rank.proc_info.as_ref().map_or_else(
        || ValueField::Text("?".to_owned()),
        |p| {
            p.rss_bytes.map_or_else(
                || ValueField::Text("?".to_owned()),
                |b| {
                    let (n, u) = format_bytes_parts(b);
                    ValueField::NumberUnit(n, u)
                },
            )
        },
    );

    out.push(ProcRow::Entry(Box::new(ProcEntry {
        pid: rank.pid.to_string(),
        user,
        container,
        gpu_label,
        gpus: rank.gpus.clone(),
        mem,
        gpu_share,
        enc_share,
        dec_share,
        cpu,
        rss,
        command,
        rank_suffix,
        dim_row: false,
    })));
}

fn collect_proc_rows(ctx: &RenderCtx<'_>) -> Vec<ProcRow> {
    let Some(snap) = ctx.model.latest_snapshot() else {
        return vec![ProcRow::Notice {
            text: " No snapshot available.".to_owned(),
            gpus: Vec::new(),
        }];
    };

    if matches!(snap.processes, ProcessList::Unavailable) {
        return vec![ProcRow::Notice {
            text: " Process information unavailable (NVML).".to_owned(),
            gpus: Vec::new(),
        }];
    }

    let mut rows = Vec::new();
    // Scrolling targets the first row on a GPU, including a partially listed one.
    for gpu in ctx.model.gpus() {
        if !gpu.latest.nvml_visible {
            rows.push(ProcRow::Notice {
                text: format!(" Process list incomplete for GPU {} (NVML).", gpu.index),
                gpus: vec![gpu.index],
            });
        }
    }

    for job in ctx.model.jobs() {
        push_job_rows(job, &mut rows);
    }

    if rows.is_empty() {
        rows.push(ProcRow::Notice {
            text: " No GPU processes running.".to_owned(),
            gpus: Vec::new(),
        });
    }

    rows
}

fn render_value_field(
    field: &ValueField,
    width: usize,
    num_style: Style,
    dim_style: Style,
) -> Vec<CellSpan> {
    match field {
        ValueField::Empty => vec![CellSpan::blank(width)],
        ValueField::Text(s) => {
            let st = if s == "-" || s == "\u{2013}" || s == "?" {
                dim_style
            } else {
                num_style
            };
            let clipped = ellipsis(s, width.saturating_sub(1));
            vec![CellSpan::new(pad_right(&clipped, width), st)]
        }
        ValueField::NumberUnit(n, u) => number_unit_padded(n, u, width, num_style, dim_style),
    }
}

fn render_entry_spans(
    entry: &ProcEntry,
    highlighted: bool,
    cols: &[FittedColumn<ProcCol>],
    pal: &Palette,
) -> Vec<CellSpan> {
    let dim_style = Style::new().fg(pal.dim);
    let text_style = Style::new().fg(pal.text);
    let bright_style = Style::new().fg(pal.bright);
    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);
    let base_num_style = if entry.dim_row { dim_style } else { text_style };

    let mut row_spans = Vec::with_capacity(cols.len() * 2);
    for col in cols {
        let w = col.width;
        match col.id {
            ProcCol::Pid => {
                let txt = if entry.pid.is_empty() {
                    String::new()
                } else {
                    format!("  {}", entry.pid)
                };
                let clipped = ellipsis(&txt, w.saturating_sub(1));
                row_spans.push(CellSpan::new(pad_right(&clipped, w), base_num_style));
            }
            ProcCol::User => {
                let st = if entry.user == "?" {
                    dim_style
                } else {
                    base_num_style
                };
                let clipped = ellipsis(&entry.user, w.saturating_sub(1));
                row_spans.push(CellSpan::new(pad_right(&clipped, w), st));
            }
            ProcCol::Container => {
                let clipped = ellipsis(&entry.container, w.saturating_sub(1));
                row_spans.push(CellSpan::new(pad_right(&clipped, w), dim_style));
            }
            ProcCol::Gpu => {
                let st = if highlighted {
                    accent_bold
                } else if entry.gpu_label == "-" {
                    dim_style
                } else {
                    base_num_style
                };
                let clipped = ellipsis(&entry.gpu_label, w.saturating_sub(1));
                row_spans.push(CellSpan::new(pad_right(&clipped, w), st));
            }
            ProcCol::Mem => {
                row_spans.extend(render_value_field(&entry.mem, w, base_num_style, dim_style));
            }
            ProcCol::GpuShare => {
                row_spans.extend(render_value_field(
                    &entry.gpu_share,
                    w,
                    base_num_style,
                    dim_style,
                ));
            }
            ProcCol::Enc => {
                row_spans.extend(render_value_field(
                    &entry.enc_share,
                    w,
                    base_num_style,
                    dim_style,
                ));
            }
            ProcCol::Dec => {
                row_spans.extend(render_value_field(
                    &entry.dec_share,
                    w,
                    base_num_style,
                    dim_style,
                ));
            }
            ProcCol::Cpu => {
                if entry.cpu.is_empty() {
                    row_spans.push(CellSpan::blank(w));
                } else if entry.cpu == "?" {
                    row_spans.push(CellSpan::new(pad_right("?", w), dim_style));
                } else {
                    let clipped = ellipsis(&entry.cpu, w.saturating_sub(1));
                    row_spans.push(CellSpan::new(pad_right(&clipped, w), base_num_style));
                }
            }
            ProcCol::Rss => {
                row_spans.extend(render_value_field(&entry.rss, w, base_num_style, dim_style));
            }
            ProcCol::Command => {
                let cmd_st = if entry.dim_row {
                    dim_style
                } else {
                    bright_style
                };
                let formatted = format_command_cell(&entry.command, &entry.rank_suffix, w);
                row_spans.push(CellSpan::new(formatted, cmd_st));
            }
        }
    }
    row_spans
}

fn format_command_cell(command: &str, rank_suffix: &str, width: usize) -> String {
    if rank_suffix.is_empty() {
        return pad_right(&ellipsis(command, width), width);
    }
    let full = format!("{command}{rank_suffix}");
    if cell_width(&full) <= width {
        return pad_right(&full, width);
    }
    let suffix_w = cell_width(rank_suffix);
    if width >= suffix_w + 4 {
        let clipped = ellipsis(command, width - suffix_w);
        return pad_right(&format!("{clipped}{rank_suffix}"), width);
    }
    pad_right(&ellipsis(&full, width), width)
}

fn render_proc_row(
    row: &ProcRow,
    selected_gpu: u32,
    cols: &[FittedColumn<ProcCol>],
    iw: usize,
    pal: &Palette,
) -> CellLine {
    let dim_style = Style::new().fg(pal.dim);
    let highlighted = row.gpus().contains(&selected_gpu);

    let mut spans = match row {
        ProcRow::Notice { text, .. } => vec![exact_span(text, iw, dim_style)],
        ProcRow::Entry(entry) => render_entry_spans(entry, highlighted, cols, pal),
    };

    if let Some(&target_gpu) = row
        .gpus()
        .iter()
        .find(|&&g| g == selected_gpu)
        .or_else(|| row.gpus().first())
    {
        for span in &mut spans {
            span.target = Some(HitTarget::GpuRow(target_gpu));
        }
    }
    if highlighted {
        for span in &mut spans {
            if span.style.bg.is_none() {
                span.style = span.style.bg(pal.selected_bg);
            }
        }
    }
    CellLine::new(spans)
}

fn build_footnote_text(ctx: &RenderCtx<'_>) -> String {
    let mut base = "* GPU% is the driver's per-process share: how often any kernel was running. SM, tensor and HBM counters exist per GPU only.".to_owned();

    if let Some((_, sel_gpu)) = ctx.selected_gpu_state()
        && let Some(sm) = sel_gpu.latest.prof.sm_active.value()
    {
        let mut share_sum = 0.0_f32;
        let mut has_share = false;
        for job in ctx.model.jobs() {
            for rank in &job.ranks {
                for u in &rank.usages {
                    if u.gpu_index == sel_gpu.index
                        && let Some(s) = u.share
                    {
                        share_sum += s;
                        has_share = true;
                    }
                }
            }
        }
        if has_share {
            let share_pct = round_pct_f32(share_sum.clamp(0.0, 1.0));
            let sm_pct = round_pct_f32(sm);
            if share_pct != sm_pct {
                let _ = write!(
                    base,
                    " GPU {} shows {share_pct}% here but SM active {sm_pct}%.",
                    sel_gpu.index
                );
            }
        }
    }

    base
}

/// Renders the `GPU` processes view of `body_height` rows and `width` columns.
pub(crate) fn render_processes(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    body_height: usize,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let bordered = standard_view_bordered(width, body_height);
    let iw = inner_width(width, bordered);
    let ih = inner_height(body_height, bordered);

    let rows = collect_proc_rows(ctx);
    let cols = fit_columns(processes_columns_with_media(ctx.state.show_media), iw);

    let footnote_txt = build_footnote_text(ctx);
    let footnote_lines = word_wrap(&footnote_txt, iw.saturating_sub(2));
    let pr = allocate_processes(width, body_height, rows.len(), footnote_lines.len());

    let sel_row = rows
        .iter()
        .position(|r| r.gpus().contains(&ctx.selected_gpu))
        .unwrap_or(0);
    let st = window_start(rows.len(), pr.visible_rows, sel_row);

    let dim_style = Style::new().fg(pal.dim);
    let mut lines = Vec::with_capacity(ih);
    if ih > 0 {
        let hdr_spans: Vec<CellSpan> = cols
            .iter()
            .map(|c| CellSpan::new(pad_right(c.id.header(c.width), c.width), dim_style))
            .collect();
        lines.push(CellLine::new(hdr_spans));

        for row in rows.iter().skip(st).take(pr.visible_rows) {
            lines.push(render_proc_row(row, ctx.selected_gpu, &cols, iw, &pal));
        }

        if pr.footnote_rows > 0 {
            lines.push(CellLine::default());
            for fl in &footnote_lines {
                lines.push(CellLine::new(vec![exact_span(
                    &format!(" {fl}"),
                    iw,
                    dim_style,
                )]));
            }
        }
    }

    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);
    let mut title = vec![TitleSegment::keep("processes", title_bold)];
    if pr.visible_rows < rows.len() && pr.visible_rows > 0 {
        let end = (st + pr.visible_rows).min(rows.len());
        title.push(TitleSegment::keep(
            format!(" {}-{end} of {}", st + 1, rows.len()),
            accent_bold,
        ));
    }
    title.push(TitleSegment::droppable(
        format!(" \u{b7} rows on GPU {} highlighted", ctx.selected_gpu),
        dim_style,
        1,
    ));

    let opts = PanelOpts::from_palette(&pal, pr.bordered).with_scroll(ScrollThumb::new(
        st,
        pr.visible_rows,
        rows.len(),
    ));
    ctx.panel_box(&title, &lines, width, body_height, opts)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::ui::ColorDepth;

    #[test]
    fn process_notices_distinguish_missing_partial_and_empty_lists() {
        use crate::layout::ViewId;
        use crate::model::Model;
        use crate::snapshot::{DcgmStatus, GpuProcess, GpuSample, Snapshot};
        use crate::views::{ViewState, render_screen};

        let render = |processes, visible| {
            let mut model = Model::new();
            model.ingest(Snapshot {
                dcgm: DcgmStatus::Connected,
                processes,
                gpus: vec![
                    GpuSample {
                        uuid: "GPU-0".into(),
                        nvml_visible: true,
                        ..GpuSample::default()
                    },
                    GpuSample {
                        uuid: "GPU-1".into(),
                        index: 1,
                        nvml_visible: visible,
                        ..GpuSample::default()
                    },
                ],
                ..Snapshot::default()
            });
            let state = ViewState {
                view: ViewId::Processes,
                selected_gpu: 1,
                ..ViewState::default()
            };
            render_screen(&model, &state, 80, 24)
                .lines
                .iter()
                .map(CellLine::plain_text)
                .collect::<String>()
        };

        let failed = render(ProcessList::Unavailable, false);
        assert!(failed.contains("Process information unavailable"));
        assert!(!failed.contains("could not be loaded"));
        let partial = render(ProcessList::Listed(Vec::new()), false);
        assert!(partial.contains("Process list incomplete for GPU 1"));
        assert!(!partial.contains("No GPU processes running"));
        let jobs = (1000..1030)
            .map(|pid| GpuProcess {
                pid,
                gpu_uuid: "GPU-1".into(),
                ..GpuProcess::default()
            })
            .collect();
        let partial = render(ProcessList::Listed(jobs), false);
        assert!(partial.contains("Process list incomplete for GPU 1"));
        assert!(partial.contains("1000"));
        let idle = render(ProcessList::Listed(Vec::new()), true);
        assert!(idle.contains("No GPU processes running"));
    }

    #[test]
    fn pid_column_keeps_gap_before_user_for_seven_digit_pids() {
        let entry = ProcEntry {
            pid: "1234567".to_owned(),
            user: "researcher".to_owned(),
            container: "-".to_owned(),
            gpu_label: "0".to_owned(),
            gpus: vec![0],
            mem: ValueField::NumberUnit("64.0".to_owned(), "G"),
            gpu_share: ValueField::NumberUnit("80".to_owned(), "%"),
            enc_share: ValueField::Text("\u{2013}".to_owned()),
            dec_share: ValueField::Text("\u{2013}".to_owned()),
            cpu: "150".to_owned(),
            rss: ValueField::NumberUnit("128".to_owned(), "G"),
            command: "sglang::scheduler".to_owned(),
            rank_suffix: String::new(),
            dim_row: false,
        };
        let pal = Palette::new(ColorDepth::TrueColor);

        // Narrow width (8): truncated PID still leaves a trailing space before USER.
        let narrow_cols = [
            FittedColumn {
                id: ProcCol::Pid,
                width: 8,
            },
            FittedColumn {
                id: ProcCol::User,
                width: 7,
            },
        ];
        let narrow =
            CellLine::new(render_entry_spans(&entry, false, &narrow_cols, &pal)).plain_text();
        assert_eq!(narrow, "  1234\u{2026} resea\u{2026} ");

        // Wide width (10): full 7-digit PID fits with a trailing space before USER.
        let wide_cols = [
            FittedColumn {
                id: ProcCol::Pid,
                width: 10,
            },
            FittedColumn {
                id: ProcCol::User,
                width: 11,
            },
        ];
        let wide = CellLine::new(render_entry_spans(&entry, false, &wide_cols, &pal)).plain_text();
        assert_eq!(wide, "  1234567 researcher ");
    }

    #[test]
    fn multi_rank_long_commands_preserve_trailing_rank_badge() {
        use crate::model::jobs::{JobRank, RankGpuUsage, WorkerSummary};

        let make_rank = |pid: u32, rk: u32| JobRank {
            pid,
            proc_info: Some(ProcInfo {
                pid,
                ppid: 4000,
                user: Some("researcher".to_owned()),
                comm: "python3".to_owned(),
                cmdline: Some(
                    "/opt/conda/envs/train/bin/python3 /workspace/pretrain_transformer.py --tp 8"
                        .to_owned(),
                ),
                container: None,
                cpu_cores: 4.0,
                rss_bytes: Some(16 << 30),
                ..ProcInfo::default()
            }),
            local_rank: Some(rk),
            gpus: vec![rk],
            usages: vec![RankGpuUsage {
                gpu_index: rk,
                gpu_instance: None,
                used_bytes: Some(60 << 30),
                share: Some(0.95),
                enc_share: None,
                dec_share: None,
            }],
            gpu_mem_bytes: 60 << 30,
            mean_share: Some(0.95),
            mean_enc_share: None,
            mean_dec_share: None,
        };

        let job = Job {
            root_pid: 4000,
            root_proc: None,
            root_holds_gpu: false,
            user: Some("researcher".to_owned()),
            container: None,
            name: "torchrun".to_owned(),
            label: "torchrun".to_owned(),
            gpus: vec![0, 1],
            gpu_mem_bytes: 120 << 30,
            ranks: vec![make_rank(4001, 0), make_rank(4002, 1)],
            workers: WorkerSummary::default(),
            outlier_gpus: Vec::new(),
            stragglers: Vec::new(),
            spin_wait_gpus: Vec::new(),
        };

        let mut rows = Vec::new();
        push_job_rows(&job, &mut rows);
        assert_eq!(rows.len(), 3);

        let pal = Palette::new(ColorDepth::TrueColor);
        let cmd_col = [FittedColumn {
            id: ProcCol::Command,
            width: 34,
        }];
        let ProcRow::Entry(rank0) = &rows[1] else {
            panic!("expected rank 0 entry");
        };
        let ProcRow::Entry(rank1) = &rows[2] else {
            panic!("expected rank 1 entry");
        };
        let line0 = CellLine::new(render_entry_spans(rank0, false, &cmd_col, &pal)).plain_text();
        let line1 = CellLine::new(render_entry_spans(rank1, false, &cmd_col, &pal)).plain_text();
        assert_eq!(line0.chars().count(), 34);
        assert!(line0.ends_with(" (rank 0)"), "{line0:?}");
        assert!(line0.contains('\u{2026}'), "{line0:?}");
        assert!(line1.ends_with(" (rank 1)"), "{line1:?}");

        // Wide column fits full command + suffix without ellipsis; tiny column clips safely.
        assert_eq!(
            format_command_cell("├ python train.py", " (rank 0)", 30),
            "├ python train.py (rank 0)    "
        );
        assert_eq!(
            format_command_cell("├ python train.py", " (rank 0)", 8)
                .chars()
                .count(),
            8
        );
    }

    #[test]
    fn processes_optional_media_columns_render_enc_and_dec_shares() {
        use crate::layout::ViewId;
        use crate::model::Model;
        use crate::snapshot::{GpuProcess, GpuSample, HostSample, ProcInfo, ProcessList, Snapshot};
        use crate::views::{ViewState, render_screen};

        let mut model = Model::new();
        model.ingest(Snapshot {
            gpus: vec![GpuSample {
                index: 0,
                uuid: "GPU-0".to_owned(),
                nvml_visible: true,
                ..GpuSample::default()
            }],
            processes: ProcessList::Listed(vec![GpuProcess {
                pid: 4242,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: None,
                used_bytes: Some(2 << 30),
                share: Some(0.55),
                enc_share: Some(0.28),
                dec_share: Some(0.74),
            }]),
            host: HostSample {
                procs: vec![ProcInfo {
                    pid: 4242,
                    ppid: 1,
                    user: Some("alice".to_owned()),
                    comm: "ffmpeg".to_owned(),
                    cmdline: Some("ffmpeg -hwaccel cuda -i in.mp4 out.mp4".to_owned()),
                    cpu_cores: 1.0,
                    rss_bytes: Some(1 << 30),
                    ..ProcInfo::default()
                }],
                ..HostSample::default()
            },
            ..Snapshot::default()
        });

        let hidden = render_screen(
            &model,
            &ViewState {
                view: ViewId::Processes,
                ..ViewState::default()
            },
            120,
            20,
        );
        let hidden_txt: String = hidden
            .lines
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!hidden_txt.contains("ENC%") && !hidden_txt.contains("DEC%"));

        let shown = render_screen(
            &model,
            &ViewState {
                view: ViewId::Processes,
                show_media: true,
                ..ViewState::default()
            },
            120,
            20,
        );
        assert!(shown.cuts.is_empty(), "{:?}", shown.cuts);
        let shown_txt: String = shown
            .lines
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            shown_txt.contains("ENC%")
                && shown_txt.contains("DEC%")
                && shown_txt.contains("28%")
                && shown_txt.contains("74%"),
            "{shown_txt}"
        );
    }
}
