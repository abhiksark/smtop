// src/views/overview.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Primary overview screen: `GPU` & `MIG` table, split/inline `GPU` detail,
//! job-average history graphs, `SM` active heat strip, and host/jobs panels.

use std::collections::BTreeMap;

use ratatui::style::{Modifier, Style};

use crate::layout::{
    FittedColumn, OverviewCol, allocate_overview, fit_columns, inner_height, inner_width,
    overview_columns_with_media, overview_split, window_start,
};
use crate::model::jobs::format_gpu_list;
use crate::model::{GpuState, Job, MigState, TimelineMetric};
use crate::snapshot::{NicSample, ProcessList, reasons};
use crate::ui::{
    CellLine, CellSpan, GraphSeries, HitTarget, MetricHue, PanelOpts, ScrollThumb, TitleSegment,
    Tone, cell_width, ellipsis, exact_span, graph_stack, heat_strip_spans, pad_right, sparkline,
    styled_bar, time_axis_row,
};
use crate::views::format::{
    GIB_F64, dash_cell, hint_tone_to_ui, memory_cell, metric_ratio_cell, power_cell, ring_tail_f32,
    round_pct_f32, temp_cell,
};
use crate::views::{RenderCtx, detail};

#[derive(Clone, Copy)]
enum TableEntry {
    Gpu { gpu_pos: usize },
    Mig { gpu_pos: usize, mig_pos: usize },
    Empty,
}

fn collect_table_entries(gpus: &[GpuState]) -> Vec<TableEntry> {
    if gpus.is_empty() {
        return vec![TableEntry::Empty];
    }
    let mut entries = Vec::with_capacity(gpus.len());
    for (gpu_pos, gpu) in gpus.iter().enumerate() {
        entries.push(TableEntry::Gpu { gpu_pos });
        for mig_pos in 0..gpu.migs.len() {
            entries.push(TableEntry::Mig { gpu_pos, mig_pos });
        }
    }
    entries
}

fn render_gpu_index_cell(
    gpu: &GpuState,
    on: bool,
    width: usize,
    ctx: &RenderCtx<'_>,
) -> Vec<CellSpan> {
    let pal = ctx.palette;
    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);
    let idx_style = if on {
        Style::new().fg(pal.bright).add_modifier(Modifier::BOLD)
    } else {
        Style::new().fg(pal.text)
    };
    let warn_style = Style::new().fg(pal.warn);
    let idx_str = format!("{:>2}", gpu.index);

    if 4 + idx_str.len() <= width {
        let mut spans = vec![
            CellSpan::plain(" "),
            CellSpan::new(if on { "\u{25b8}" } else { " " }, accent_bold),
            CellSpan::new(idx_str.clone(), idx_style),
            CellSpan::plain(" "),
            CellSpan::new(if gpu.is_outlier { "\u{25c6}" } else { " " }, warn_style),
        ];
        let rem = width.saturating_sub(4 + idx_str.len());
        if rem > 0 {
            spans.push(CellSpan::blank(rem));
        }
        spans
    } else {
        vec![exact_span(&idx_str, width, idx_style)]
    }
}

fn render_gpu_table_row(
    ctx: &RenderCtx<'_>,
    gpu: &GpuState,
    cols: &[FittedColumn<OverviewCol>],
) -> CellLine {
    let pal = ctx.palette;
    let on = gpu.index == ctx.selected_gpu;
    let dim_style = Style::new().fg(pal.dim);

    let nv_reading = if gpu.latest.nvlink_tx_bytes_per_s.value().is_some()
        || gpu.latest.nvlink_rx_bytes_per_s.value().is_some()
    {
        gpu.history.nvlink_util.latest().copied().flatten()
    } else {
        None
    };
    let throttled =
        (gpu.latest.clocks.event_reasons.value().unwrap_or(0) & reasons::SW_POWER_CAP) != 0;

    let ratio = |val: Option<f32>, w: usize, hue: MetricHue| {
        metric_ratio_cell(val, w, ctx.state.scheme, ctx.state.depth, hue, &pal)
    };
    let mut spans = Vec::with_capacity(cols.len() * 3);
    for col in cols {
        let w = col.width;
        match col.id {
            OverviewCol::Gpu => spans.extend(render_gpu_index_cell(gpu, on, w, ctx)),
            OverviewCol::Sm => {
                spans.extend(ratio(gpu.latest.prof.sm_active.value(), w, MetricHue::Sm));
            }
            OverviewCol::Tensor => {
                spans.extend(ratio(gpu.latest.prof.tensor.value(), w, MetricHue::Tensor));
            }
            OverviewCol::Dram => {
                spans.extend(ratio(gpu.latest.prof.dram.value(), w, MetricHue::Dram));
            }
            OverviewCol::Nvlink => spans.extend(ratio(nv_reading, w, MetricHue::Nvlink)),
            OverviewCol::Memory => spans.extend(memory_cell(
                gpu.latest.fb_used_bytes,
                gpu.latest.fb_total_bytes,
                w,
                ctx.state.scheme,
                ctx.state.depth,
                &pal,
            )),
            OverviewCol::Power => spans.extend(power_cell(gpu.latest.power_w, throttled, w, &pal)),
            OverviewCol::Temp => spans.extend(temp_cell(gpu.latest.gpu_temp_c, w, &pal)),
            OverviewCol::Enc => {
                spans.extend(ratio(gpu.latest.enc_util.value(), w, MetricHue::Media));
            }
            OverviewCol::Dec => {
                spans.extend(ratio(gpu.latest.dec_util.value(), w, MetricHue::Media));
            }
            OverviewCol::Hint => {
                let hint_style = Style::new().fg(pal.tone(hint_tone_to_ui(gpu.hint.tone)));
                if w >= 2 {
                    spans.push(exact_span(gpu.hint.label, w - 1, hint_style));
                    spans.push(CellSpan::blank(1));
                } else {
                    spans.push(exact_span(gpu.hint.label, w, hint_style));
                }
            }
            OverviewCol::Spark => {
                let sw = w.saturating_sub(2);
                if sw > 0 && gpu.history.sm_active.iter_last(sw).any(Option::is_some) {
                    let vals = ring_tail_f32(&gpu.history.sm_active, sw);
                    spans.push(CellSpan::blank(2));
                    spans.extend(
                        sparkline(&vals, sw, ctx.state.scheme, ctx.state.depth, MetricHue::Sm)
                            .spans,
                    );
                } else {
                    spans.extend(dash_cell(w, dim_style));
                }
            }
        }
    }

    let target = HitTarget::GpuRow(gpu.index);
    for span in &mut spans {
        span.target = Some(target);
        if on && span.style.bg.is_none() {
            span.style = span.style.bg(pal.selected_bg);
        }
    }
    CellLine::new(spans)
}

fn render_mig_table_row(
    ctx: &RenderCtx<'_>,
    gpu: &GpuState,
    mig: &MigState,
    is_last_slice: bool,
    cols: &[FittedColumn<OverviewCol>],
) -> CellLine {
    let pal = ctx.palette;
    let dim_style = Style::new().fg(pal.dim);
    let branch = if is_last_slice {
        '\u{2514}'
    } else {
        '\u{251c}'
    };

    let mut spans = Vec::with_capacity(cols.len() * 2);
    for col in cols {
        let w = col.width;
        match col.id {
            OverviewCol::Gpu => {
                spans.push(exact_span(
                    &format!("   {branch} {}", mig.gpu_instance),
                    w,
                    dim_style,
                ));
            }
            OverviewCol::Sm => spans.extend(metric_ratio_cell(
                mig.latest.prof.sm_active.value(),
                w,
                ctx.state.scheme,
                ctx.state.depth,
                MetricHue::Sm,
                &pal,
            )),
            OverviewCol::Tensor => spans.extend(metric_ratio_cell(
                mig.latest.prof.tensor.value(),
                w,
                ctx.state.scheme,
                ctx.state.depth,
                MetricHue::Tensor,
                &pal,
            )),
            OverviewCol::Dram => spans.extend(metric_ratio_cell(
                mig.latest.prof.dram.value(),
                w,
                ctx.state.scheme,
                ctx.state.depth,
                MetricHue::Dram,
                &pal,
            )),
            OverviewCol::Nvlink | OverviewCol::Enc | OverviewCol::Dec => {
                spans.extend(dash_cell(w, dim_style));
            }
            OverviewCol::Memory => spans.extend(memory_cell(
                mig.latest.fb_used_bytes,
                mig.latest.fb_total_bytes,
                w,
                ctx.state.scheme,
                ctx.state.depth,
                &pal,
            )),
            OverviewCol::Power | OverviewCol::Temp => spans.push(CellSpan::blank(w)),
            OverviewCol::Hint => {
                let profile = if mig.latest.profile.trim().is_empty() {
                    "MIG"
                } else {
                    mig.latest.profile.trim()
                };
                if w >= 2 {
                    spans.push(exact_span(profile, w - 1, dim_style));
                    spans.push(CellSpan::blank(1));
                } else {
                    spans.push(exact_span(profile, w, dim_style));
                }
            }
            OverviewCol::Spark => {
                let sw = w.saturating_sub(2);
                if sw > 0 && mig.history.sm_active.iter_last(sw).any(Option::is_some) {
                    let vals = ring_tail_f32(&mig.history.sm_active, sw);
                    spans.push(CellSpan::blank(2));
                    spans.extend(
                        sparkline(&vals, sw, ctx.state.scheme, ctx.state.depth, MetricHue::Sm)
                            .spans,
                    );
                } else {
                    spans.extend(dash_cell(w, dim_style));
                }
            }
        }
    }

    let target = HitTarget::GpuRow(gpu.index);
    for span in &mut spans {
        span.target = Some(target);
    }
    CellLine::new(spans)
}

fn render_gpu_table_box(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    box_height: usize,
    bordered: bool,
    entries: &[TableEntry],
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let iw = inner_width(width, bordered);
    let ih = inner_height(box_height, bordered);
    let vis = ih.saturating_sub(1);
    let gpus = ctx.model.gpus();

    let sel_entry = entries
        .iter()
        .position(|e| {
            matches!(
                e,
                TableEntry::Gpu { gpu_pos } if gpus[*gpu_pos].index == ctx.selected_gpu
            )
        })
        .unwrap_or(0);
    let st = window_start(entries.len(), vis, sel_entry);
    let cols = fit_columns(
        overview_columns_with_media(ctx.model.has_nvlink(), ctx.state.show_media),
        iw,
    );

    let dim_style = Style::new().fg(pal.dim);
    let mut lines = Vec::with_capacity(ih);
    if ih > 0 {
        let hdr_spans: Vec<CellSpan> = cols
            .iter()
            .map(|c| {
                if c.id == OverviewCol::Spark {
                    exact_span(
                        &format!("  SM \u{b7} last {} s", c.width.saturating_sub(2)),
                        c.width,
                        dim_style,
                    )
                } else {
                    CellSpan::new(pad_right(c.id.header(c.width), c.width), dim_style)
                }
            })
            .collect();
        lines.push(CellLine::new(hdr_spans));

        for entry in entries.iter().skip(st).take(vis) {
            match *entry {
                TableEntry::Gpu { gpu_pos } => {
                    lines.push(render_gpu_table_row(ctx, &gpus[gpu_pos], &cols));
                }
                TableEntry::Mig { gpu_pos, mig_pos } => {
                    let gpu = &gpus[gpu_pos];
                    let is_last = mig_pos + 1 == gpu.migs.len();
                    lines.push(render_mig_table_row(
                        ctx,
                        gpu,
                        &gpu.migs[mig_pos],
                        is_last,
                        &cols,
                    ));
                }
                TableEntry::Empty => {
                    lines.push(CellLine::new(vec![exact_span(
                        " No GPUs reported.",
                        iw,
                        dim_style,
                    )]));
                }
            }
        }
    }

    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);
    let mut title = vec![TitleSegment::keep("gpus", title_bold)];
    if entries.len() > vis && vis > 0 {
        let end = (st + vis).min(entries.len());
        title.push(TitleSegment::keep(
            format!(" {}-{end} of {}", st + 1, entries.len()),
            accent_bold,
        ));
    }
    title.push(TitleSegment::droppable(" \u{b7} bars = now", dim_style, 4));
    title.push(TitleSegment::droppable(
        " \u{b7} hint = last 10 s",
        dim_style,
        3,
    ));
    if gpus.iter().any(|g| g.is_outlier) || ctx.model.jobs().iter().any(|j| j.gpus.len() >= 3) {
        title.push(TitleSegment::droppable(
            " \u{b7} \u{25c6} = differs from the rest",
            dim_style,
            2,
        ));
    }

    let opts = PanelOpts::from_palette(&pal, bordered).with_scroll(ScrollThumb::new(
        st,
        vis,
        entries.len(),
    ));
    ctx.panel_box(&title, &lines, width, box_height, opts)
}

fn render_history_box(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    box_height: usize,
    bordered: bool,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let iw = inner_width(width, bordered);
    let ih = inner_height(box_height, bordered);
    let lab = if iw >= 60 { 15 } else { 0 };
    let gw = iw.saturating_sub(lab);
    let samples = gw.saturating_mul(2).max(1);

    let defs = [
        ("SM active", TimelineMetric::SmActive, MetricHue::Sm),
        ("Tensor", TimelineMetric::Tensor, MetricHue::Tensor),
        ("HBM bw", TimelineMetric::Hbm, MetricHue::Dram),
    ];

    let mut backing: Vec<(Vec<f32>, String)> = Vec::with_capacity(defs.len());
    for &(_, metric, _) in &defs {
        let (vals, latest) = ctx
            .model
            .job_average_graph(ctx.selected_gpu, metric, samples);
        let readout = latest.map_or_else(
            || "   \u{2013}".to_owned(),
            |v| format!("{:>3}%", round_pct_f32(v)),
        );
        backing.push((vals, readout));
    }

    let series: Vec<GraphSeries<'_>> = defs
        .iter()
        .zip(backing.iter())
        .map(|(&(name, _, hue), (vals, rd))| GraphSeries::new(name, vals, hue, rd))
        .collect();

    let lines = graph_stack(&series, gw, ih, lab, ctx.state.scheme, ctx.state.depth);
    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    let dim_style = Style::new().fg(pal.dim);
    let subtitle = if ctx.model.job_for_gpu(ctx.selected_gpu).is_some() {
        " \u{b7} average of the job's GPUs"
    } else if ctx.model.gpus().len() > 1 {
        " \u{b7} average of all GPUs"
    } else {
        " \u{b7} SM active"
    };
    let title = [
        TitleSegment::keep("history", title_bold),
        TitleSegment::droppable(subtitle, dim_style, 1),
    ];
    ctx.panel_box(
        &title,
        &lines,
        width,
        box_height,
        PanelOpts::from_palette(&pal, bordered),
    )
}

fn render_heat_box(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    box_height: usize,
    bordered: bool,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let iw = inner_width(width, bordered);
    let ih = inner_height(box_height, bordered);
    let lab = 8.min(iw);
    let cw = iw.saturating_sub(lab);
    let dim_style = Style::new().fg(pal.dim);
    let text_style = Style::new().fg(pal.text);
    let bright_bold = Style::new().fg(pal.bright).add_modifier(Modifier::BOLD);

    let mut lines = Vec::with_capacity(ih);
    if ih > 0 {
        lines.push(CellLine::new(vec![
            CellSpan::blank(lab),
            time_axis_row(cw, dim_style),
        ]));
        for gpu in ctx.model.gpus().iter().take(ih.saturating_sub(1)) {
            let on = gpu.index == ctx.selected_gpu;
            let prefix = if on { " \u{25b8}" } else { "  " };
            let label = exact_span(
                &format!("{prefix} GPU{}", gpu.index),
                lab,
                if on { bright_bold } else { text_style },
            )
            .with_target(HitTarget::GpuRow(gpu.index));
            let buckets = ctx.model.time_window().heat(&gpu.history.sm_active, cw);
            let strip =
                heat_strip_spans(&buckets, ctx.state.scheme, ctx.state.depth, MetricHue::Sm);
            let mut spans = Vec::with_capacity(1 + strip.spans.len());
            spans.push(label);
            spans.extend(strip.spans);
            lines.push(CellLine::new(spans));
        }
    }

    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    let title = [
        TitleSegment::keep("timeline", title_bold),
        TitleSegment::droppable(" \u{b7} SM active \u{b7} 1 column = 2 s", dim_style, 1),
        TitleSegment::droppable(" \u{b7} press 2 for more", dim_style, 2),
    ];
    ctx.panel_box(
        &title,
        &lines,
        width,
        box_height,
        PanelOpts::from_palette(&pal, bordered),
    )
}

fn is_mig_only_job(job: &Job) -> bool {
    !job.ranks.is_empty()
        && job
            .ranks
            .iter()
            .flat_map(|r| &r.usages)
            .all(|u| u.gpu_instance.is_some())
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn build_host_panel_lines(ctx: &RenderCtx<'_>, hiw: usize) -> Vec<CellLine> {
    let pal = ctx.palette;
    let text_style = Style::new().fg(pal.text);
    let dim_style = Style::new().fg(pal.dim);

    let Some(snap) = ctx.model.latest_snapshot() else {
        return vec![CellLine::new(vec![exact_span(
            " No host data",
            hiw,
            dim_style,
        )])];
    };
    let hs = &snap.host;
    let cpu_bar = styled_bar(
        hs.cpu_busy,
        10,
        ctx.state.scheme,
        ctx.state.depth,
        MetricHue::Cpu,
        Tone::Text,
    );
    let cpu_pct = round_pct_f32(hs.cpu_busy);
    let cores_room = hiw.saturating_sub(22);
    let cores_txt = if hs.cores > 0 {
        format!("  {} cores", hs.cores)
    } else {
        String::new()
    };

    let ram_frac = if hs.ram_total_bytes > 0 {
        ((hs.ram_used_bytes as f64) / (hs.ram_total_bytes as f64)) as f32
    } else {
        0.0
    };
    let ram_bar = styled_bar(
        ram_frac,
        10,
        ctx.state.scheme,
        ctx.state.depth,
        MetricHue::Memory,
        Tone::Text,
    );
    let ram_u = ((hs.ram_used_bytes as f64) / GIB_F64).round() as u64;
    let ram_t = ((hs.ram_total_bytes as f64) / GIB_F64).round() as u64;

    let dr = hs.disk_read_bytes_per_s.max(0.0) / 1.0e9;
    let dw = hs.disk_write_bytes_per_s.max(0.0) / 1.0e9;
    let dw_style = if dw > 2.0 {
        Style::new()
            .fg(pal.hue(MetricHue::Disk))
            .add_modifier(Modifier::BOLD)
    } else {
        text_style
    };

    let nic_total: f64 = hs
        .nics
        .iter()
        .map(|n| (n.tx_bytes_per_s + n.rx_bytes_per_s).max(0.0))
        .sum::<f64>()
        / 1.0e9;
    let nic_num = format!("{nic_total:.1}");
    let nic_meta_room = hiw.saturating_sub(15 + nic_num.len());
    let nic_meta = format_nic_meta(&hs.nics, nic_meta_room);

    vec![
        CellLine::new(vec![
            CellSpan::new(" CPU   ", text_style),
            cpu_bar,
            CellSpan::new(format!(" {cpu_pct:>3}"), text_style),
            CellSpan::new("%", dim_style),
            exact_span(&cores_txt, cores_room, dim_style),
        ]),
        CellLine::new(vec![
            CellSpan::new(" RAM   ", text_style),
            ram_bar,
            CellSpan::new(format!(" {ram_u}"), text_style),
            exact_span(
                &format!("/{ram_t} GB"),
                hiw.saturating_sub(18 + ram_u.to_string().len()),
                dim_style,
            ),
        ]),
        CellLine::new(vec![
            CellSpan::new(" disk  ", text_style),
            CellSpan::new("read ", dim_style),
            CellSpan::new(format!("{dr:.1}"), text_style),
            CellSpan::new("  write ", dim_style),
            CellSpan::new(format!("{dw:.1}"), dw_style),
            CellSpan::new(" GB/s", dim_style),
        ]),
        CellLine::new(vec![
            CellSpan::new(" NIC   ", text_style),
            CellSpan::new("\u{2191}\u{2193} ", dim_style),
            CellSpan::new(nic_num, text_style),
            CellSpan::new(" GB/s", dim_style),
            exact_span(&nic_meta, nic_meta_room, dim_style),
        ]),
    ]
}

fn format_mig_jobs_summary(mig_jobs: &[&Job], jiw: usize, dim_style: Style) -> CellLine {
    let mut mig_gpus: Vec<u32> = mig_jobs
        .iter()
        .flat_map(|mj| mj.gpus.iter().copied())
        .collect();
    mig_gpus.sort_unstable();
    mig_gpus.dedup();
    CellLine::new(vec![exact_span(
        &format!(
            " {} MIG slice jobs on GPU {}",
            mig_jobs.len(),
            format_gpu_list(&mig_gpus)
        ),
        jiw,
        dim_style,
    )])
}

fn format_job_diagnostic_line(job: &Job) -> Option<String> {
    if !job.stragglers.is_empty() {
        if job.stragglers.len() == 1 {
            let first = &job.stragglers[0];
            let rk = first
                .local_rank
                .map_or_else(String::new, |r| format!(" (rank {r})"));
            return Some(format!(
                " \u{25c6} GPU{}{rk} straggler \u{b7} {}",
                first.gpu_index,
                first.summary_clause()
            ));
        }
        let ids: Vec<u32> = job.stragglers.iter().map(|s| s.gpu_index).collect();
        let mut ordered: Vec<_> = job.stragglers.iter().collect();
        ordered.sort_by_key(|s| (s.cause.severity_rank(), s.gpu_index));
        let worst = ordered[0];
        let same_cause = ordered.iter().all(|s| s.cause == worst.cause);
        if same_cause {
            return Some(format!(
                " \u{25c6} GPU{} stragglers \u{b7} {}",
                format_gpu_list(&ids),
                worst.summary_clause()
            ));
        }
        let mut causes = Vec::new();
        for s in &ordered {
            let entry = format!("GPU{} {}", s.gpu_index, s.cause.short_label());
            if causes.len() < 2 {
                causes.push(entry);
            }
        }
        return Some(format!(
            " \u{25c6} GPU{} stragglers \u{b7} {}",
            format_gpu_list(&ids),
            causes.join(", ")
        ));
    }
    if !job.spin_wait_gpus.is_empty() {
        let suffix = if job.spin_wait_gpus.len() == job.gpus.len() {
            "waiting on barrier"
        } else {
            "waiting while peers run"
        };
        return Some(format!(
            " \u{25b2} spin-wait on GPU {} \u{b7} {suffix}",
            format_gpu_list(&job.spin_wait_gpus)
        ));
    }
    None
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn build_jobs_panel_lines(ctx: &RenderCtx<'_>, jiw: usize) -> Vec<CellLine> {
    let pal = ctx.palette;
    let text_style = Style::new().fg(pal.text);
    let dim_style = Style::new().fg(pal.dim);
    let bright_bold = Style::new().fg(pal.bright).add_modifier(Modifier::BOLD);
    let warn_style = Style::new().fg(pal.warn);

    let ordered_jobs = ctx.model.jobs_for_selection(ctx.selected_gpu);
    let (mig_jobs, main_jobs): (Vec<&Job>, Vec<&Job>) =
        ordered_jobs.into_iter().partition(|j| is_mig_only_job(j));

    let mut job_lines: Vec<CellLine> = Vec::with_capacity(4);
    if main_jobs.is_empty() && mig_jobs.is_empty() {
        let msg = if ctx
            .model
            .latest_snapshot()
            .is_some_and(|s| matches!(s.processes, ProcessList::Unavailable))
        {
            " Process info unavailable (NVML)"
        } else if ctx.model.gpus().iter().any(|g| !g.latest.nvml_visible) {
            " Process list incomplete (NVML)"
        } else {
            " No active GPU jobs"
        };
        job_lines.push(CellLine::new(vec![exact_span(msg, jiw, dim_style)]));
    } else if main_jobs.len() == 1 {
        let j = main_jobs[0];
        job_lines.push(CellLine::new(vec![exact_span(
            &format!(" {}", j.label),
            jiw,
            bright_bold,
        )]));
        let user = j.user.as_deref().unwrap_or("?");
        let gpus_s = format_gpu_list(&j.gpus);
        job_lines.push(CellLine::new(vec![exact_span(
            &format!(" {user} \u{b7} GPU {gpus_s}"),
            jiw,
            text_style,
        )]));
        let diag = format_job_diagnostic_line(j);
        if let Some(diag_txt) = &diag {
            job_lines.push(CellLine::new(vec![exact_span(diag_txt, jiw, warn_style)]));
        }
        if !mig_jobs.is_empty() && job_lines.len() < 4 {
            if j.workers.count > 0 && job_lines.len() < 3 {
                let w_cpu = (j.workers.cpu_cores * 100.0).round() as u32;
                job_lines.push(CellLine::new(vec![exact_span(
                    &format!(
                        " {} dataloader workers \u{b7} CPU {w_cpu}%",
                        j.workers.count
                    ),
                    jiw,
                    dim_style,
                )]));
            }
            job_lines.push(format_mig_jobs_summary(&mig_jobs, jiw, dim_style));
        } else if j.workers.count > 0 && job_lines.len() < 4 {
            let w_cpu = (j.workers.cpu_cores * 100.0).round() as u32;
            job_lines.push(CellLine::new(vec![exact_span(
                &format!(
                    " {} dataloader workers \u{b7} CPU {w_cpu}%",
                    j.workers.count
                ),
                jiw,
                dim_style,
            )]));
        }
        if diag.is_none() && mig_jobs.is_empty() && job_lines.len() < 4 {
            job_lines.push(CellLine::new(vec![exact_span(
                " press 4 to see each rank",
                jiw,
                dim_style,
            )]));
        }
    } else {
        append_multi_job_lines(ctx, &main_jobs, &mig_jobs, jiw, &mut job_lines);
    }
    job_lines.truncate(4);
    job_lines
}

fn append_multi_job_lines(
    ctx: &RenderCtx<'_>,
    main_jobs: &[&Job],
    mig_jobs: &[&Job],
    jiw: usize,
    job_lines: &mut Vec<CellLine>,
) {
    let pal = ctx.palette;
    let text_style = Style::new().fg(pal.text);
    let dim_style = Style::new().fg(pal.dim);
    let bright_bold = Style::new().fg(pal.bright).add_modifier(Modifier::BOLD);
    let warn_style = Style::new().fg(pal.warn);

    let reserve_mig = usize::from(!mig_jobs.is_empty() && !main_jobs.is_empty());
    let limit = 4_usize.saturating_sub(reserve_mig);
    let shown_main = main_jobs.len().min(limit);
    let mut spare_diag_rows = limit.saturating_sub(shown_main);

    for (idx, j) in main_jobs.iter().take(shown_main).enumerate() {
        let is_sel = j.gpus.contains(&ctx.selected_gpu);
        let all_idle = !j.gpus.is_empty() && j.gpus.iter().all(|&g| ctx.model.job_idle_on(j, g));
        let has_straggler = !j.stragglers.is_empty();
        let all_spin = !j.gpus.is_empty() && j.spin_wait_gpus.len() == j.gpus.len();
        let st = if all_idle || has_straggler || all_spin {
            warn_style
        } else if is_sel && idx == 0 {
            bright_bold
        } else {
            text_style
        };
        let status_tag = if all_idle {
            " \u{b7} idle"
        } else if has_straggler {
            " \u{b7} \u{25c6} straggler"
        } else if all_spin {
            " \u{b7} spin-wait"
        } else {
            ""
        };
        job_lines.push(CellLine::new(vec![exact_span(
            &format!(
                " {} \u{b7} GPU {}{status_tag}",
                j.label,
                format_gpu_list(&j.gpus)
            ),
            jiw,
            st,
        )]));
        if spare_diag_rows > 0
            && let Some(diag) = format_job_diagnostic_line(j)
        {
            job_lines.push(CellLine::new(vec![exact_span(&diag, jiw, warn_style)]));
            spare_diag_rows -= 1;
        }
    }
    if !mig_jobs.is_empty() && job_lines.len() < 4 {
        job_lines.push(format_mig_jobs_summary(mig_jobs, jiw, dim_style));
        for mj in mig_jobs {
            if job_lines.len() >= 4 {
                break;
            }
            if let Some(diag) = format_job_diagnostic_line(mj) {
                job_lines.push(CellLine::new(vec![exact_span(&diag, jiw, warn_style)]));
            }
        }
    }
}

fn render_host_jobs_panels(ctx: &mut RenderCtx<'_>, width: usize) -> Vec<CellLine> {
    let pal = ctx.palette;
    let hw = 40.min(width / 2);
    let jw = width.saturating_sub(hw);
    let host_lines = build_host_panel_lines(ctx, inner_width(hw, true));
    let job_lines = build_jobs_panel_lines(ctx, inner_width(jw, true));

    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    let host_box = ctx.panel_box(
        &[TitleSegment::keep("host", title_bold)],
        &host_lines,
        hw,
        6,
        PanelOpts::from_palette(&pal, true),
    );
    let jobs_box = ctx.panel_box(
        &[TitleSegment::keep("jobs", title_bold)],
        &job_lines,
        jw,
        6,
        PanelOpts::from_palette(&pal, true),
    );
    ctx.hjoin(&[(hw, host_box), (jw, jobs_box)])
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn render_host_strip(ctx: &RenderCtx<'_>, width: usize) -> CellLine {
    let pal = ctx.palette;
    let dim_style = Style::new().fg(pal.dim);
    let text_style = Style::new().fg(pal.text);
    let bright_style = Style::new().fg(pal.bright);

    let Some(snap) = ctx.model.latest_snapshot() else {
        return CellLine::blank(width);
    };
    let hs = &snap.host;
    let cpu_pct = round_pct_f32(hs.cpu_busy);
    let ram_u = ((hs.ram_used_bytes as f64) / GIB_F64).round() as u64;
    let ram_t = ((hs.ram_total_bytes as f64) / GIB_F64).round() as u64;
    let dr = hs.disk_read_bytes_per_s.max(0.0) / 1.0e9;
    let dw = hs.disk_write_bytes_per_s.max(0.0) / 1.0e9;
    let dw_style = if dw > 2.0 {
        Style::new()
            .fg(pal.hue(MetricHue::Disk))
            .add_modifier(Modifier::BOLD)
    } else {
        text_style
    };
    let nic_gbs: f64 = hs
        .nics
        .iter()
        .map(|n| (n.tx_bytes_per_s + n.rx_bytes_per_s).max(0.0))
        .sum::<f64>()
        / 1.0e9;

    let parts: Vec<Vec<CellSpan>> = vec![
        vec![CellSpan::new(" host ", dim_style)],
        vec![
            CellSpan::new("CPU ", dim_style),
            CellSpan::new(cpu_pct.to_string(), text_style),
            CellSpan::new("%", dim_style),
        ],
        vec![
            CellSpan::new(" \u{b7} RAM ", dim_style),
            CellSpan::new(ram_u.to_string(), text_style),
            CellSpan::new(format!("/{ram_t}G"), dim_style),
        ],
        vec![
            CellSpan::new(" \u{b7} disk r ", dim_style),
            CellSpan::new(format!("{dr:.1}"), text_style),
            CellSpan::new(" w ", dim_style),
            CellSpan::new(format!("{dw:.1}"), dw_style),
            CellSpan::new(" GB/s", dim_style),
        ],
        vec![
            CellSpan::new(" \u{b7} NIC ", dim_style),
            CellSpan::new(format!("{nic_gbs:.1}"), text_style),
            CellSpan::new(" GB/s", dim_style),
        ],
    ];

    let mut spans = Vec::new();
    let mut used = 0_usize;
    for part in parts {
        let pw: usize = part.iter().map(CellSpan::cell_width).sum();
        if used + pw > width {
            break;
        }
        used += pw;
        spans.extend(part);
    }

    let job_summary = ctx
        .model
        .job_for_gpu(ctx.selected_gpu)
        .map(|j| j.label.clone())
        .or_else(|| ctx.model.jobs().first().map(|j| j.label.clone()));

    if let Some(lbl) = job_summary
        && width.saturating_sub(used) >= 12
    {
        let room = width - used - 7;
        let clipped = ellipsis(&lbl, room);
        used += 7 + cell_width(&clipped);
        if used <= width {
            spans.push(CellSpan::new("   job ", dim_style));
            spans.push(CellSpan::new(clipped, bright_style));
        }
    }

    CellLine::new(spans)
}

fn render_overview_main(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    body_height: usize,
) -> Vec<CellLine> {
    let gpu_count = ctx.model.gpus().len();
    let entries = collect_table_entries(ctx.model.gpus());
    let ov = allocate_overview(width, body_height, gpu_count, entries.len());

    let mut out = Vec::with_capacity(body_height);
    out.extend(render_gpu_table_box(
        ctx,
        width,
        ov.gpu_table,
        ov.bordered,
        &entries,
    ));

    if ov.inline_detail > 0 {
        out.extend(detail::render_detail(ctx, width, ov.inline_detail));
    }
    if ov.history > 0 {
        out.extend(render_history_box(ctx, width, ov.history, ov.bordered));
    }
    if ov.timeline_heat > 0 {
        out.extend(render_heat_box(ctx, width, ov.timeline_heat, ov.bordered));
    }
    if ov.host_jobs_panels > 0 {
        out.extend(render_host_jobs_panels(ctx, width));
    }

    let target_before_strip = body_height.saturating_sub(ov.host_strip);
    while out.len() < target_before_strip {
        out.push(CellLine::default());
    }
    if ov.host_strip > 0 {
        out.push(render_host_strip(ctx, width));
    }

    out
}

/// Renders the full overview screen (split-screen at `width >= 170 && gpu_count > 2`).
pub(crate) fn render_overview(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    body_height: usize,
) -> Vec<CellLine> {
    let gpu_count = ctx.model.gpus().len();
    if let Some(split) = overview_split(width, gpu_count) {
        let left = render_overview_main(ctx, split.left_width, body_height);
        let right = detail::render_detail(ctx, split.right_width, body_height);
        return ctx.hjoin(&[(split.left_width, left), (split.right_width, right)]);
    }
    render_overview_main(ctx, width, body_height)
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn format_nic_meta(nics: &[NicSample], max_cells: usize) -> String {
    if nics.is_empty() || max_cells == 0 {
        return String::new();
    }

    let mut by_gbps: BTreeMap<u64, usize> = BTreeMap::new();
    let mut rated_total = 0usize;
    for nic in nics {
        if let Some(rate) = nic.rate_bytes_per_s.filter(|&r| r.is_finite() && r > 0.0) {
            let gbps = ((rate * 8.0) / 1.0e9).round() as u64;
            if gbps > 0 {
                *by_gbps.entry(gbps).or_insert(0) += 1;
                rated_total += 1;
            }
        }
    }

    if by_gbps.is_empty() {
        return String::new();
    }
    if rated_total == nics.len() {
        if by_gbps.len() == 1
            && let Some((&gbps, &count)) = by_gbps.iter().next()
        {
            return format!(" \u{b7} {count} \u{d7} {gbps}G");
        }
        let parts: Vec<String> = by_gbps
            .iter()
            .rev()
            .map(|(&gbps, &count)| format!("{count}\u{d7}{gbps}G"))
            .collect();
        let full = format!(" \u{b7} {}", parts.join(" + "));
        if cell_width(&full) <= max_cells {
            return full;
        }
    }

    format!(" \u{b7} {} NICs", nics.len())
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn nic(gbps: Option<f64>) -> NicSample {
        NicSample {
            rate_bytes_per_s: gbps.map(|g| (g * 1.0e9) / 8.0),
            ..NicSample::default()
        }
    }

    #[test]
    fn format_nic_meta_groups_uniform_and_mixed_nic_speeds() {
        assert_eq!(format_nic_meta(&[], 20), "");
        assert_eq!(format_nic_meta(&[nic(Some(400.0))], 0), "");
        assert_eq!(format_nic_meta(&[nic(None)], 20), "");
        assert_eq!(format_nic_meta(&[nic(Some(0.05))], 20), "");

        let uniform: Vec<NicSample> = (0..8).map(|_| nic(Some(400.0))).collect();
        assert_eq!(format_nic_meta(&uniform, 20), " \u{b7} 8 \u{d7} 400G");

        let mut mixed = uniform;
        mixed.push(nic(Some(200.0)));
        assert_eq!(
            format_nic_meta(&mixed, 20),
            " \u{b7} 8\u{d7}400G + 1\u{d7}200G"
        );
        assert_eq!(format_nic_meta(&mixed, 12), " \u{b7} 9 NICs");

        let partial = vec![nic(Some(400.0)), nic(None)];
        assert_eq!(format_nic_meta(&partial, 20), " \u{b7} 2 NICs");
    }

    #[test]
    fn incomplete_process_queries_cannot_establish_an_idle_node() {
        use crate::model::Model;
        use crate::snapshot::{GpuSample, Snapshot};
        use crate::views::ViewState;

        let mut model = Model::new();
        model.ingest(Snapshot {
            processes: ProcessList::Listed(Vec::new()),
            gpus: vec![GpuSample::default()],
            ..Snapshot::default()
        });
        let state = ViewState::default();
        let lines = build_jobs_panel_lines(&RenderCtx::new(&model, &state), 60);
        assert!(lines[0].plain_text().contains("Process list incomplete"));
    }

    #[test]
    fn jobs_panel_surfaces_straggler_cause_and_spin_wait_barrier_summary() {
        use std::time::{Duration, SystemTime};

        use crate::model::Model;
        use crate::snapshot::{
            Clocks, DcgmStatus, GpuProcess, GpuSample, HostSample, ProcInfo, ProcessList,
            Profiling, Reading, Snapshot, reasons,
        };
        use crate::views::ViewState;

        let mut model = Model::new();
        let gpus: Vec<GpuSample> = (0..4_u32)
            .map(|i| GpuSample {
                index: i,
                uuid: format!("GPU-{i}"),
                name: "NVIDIA H100 80GB HBM3".to_owned(),
                nvml_visible: true,
                prof: Profiling {
                    sm_active: Reading::Value(if i == 2 { 0.50 } else { 0.86 }),
                    tensor: Reading::Value(if i == 2 { 0.35 } else { 0.70 }),
                    dram: Reading::Value(0.45),
                    ..Profiling::default()
                },
                clocks: Clocks {
                    sm_mhz: Reading::Value(if i == 2 { 1410 } else { 1980 }),
                    sm_max_mhz: Reading::Value(1980),
                    mem_max_mhz: Reading::Value(2619),
                    event_reasons: Reading::Value(if i == 2 { reasons::SW_POWER_CAP } else { 0 }),
                },
                ..GpuSample::default()
            })
            .collect();
        let mut procs = vec![ProcInfo {
            pid: 50,
            ppid: 1,
            comm: "torchrun".to_owned(),
            cmdline: Some("torchrun train.py".to_owned()),
            ..ProcInfo::default()
        }];
        let mut gpu_procs = Vec::new();
        for i in 0..4_u32 {
            procs.push(ProcInfo {
                pid: 51 + i,
                ppid: 50,
                comm: "python".to_owned(),
                local_rank: Some(i),
                ..ProcInfo::default()
            });
            gpu_procs.push(GpuProcess {
                pid: 51 + i,
                gpu_uuid: format!("GPU-{i}"),
                gpu_instance: None,
                used_bytes: Some(20 << 30),
                share: None,
                ..Default::default()
            });
        }
        model.ingest(Snapshot {
            taken_at: SystemTime::UNIX_EPOCH + Duration::from_secs(1),
            dcgm: DcgmStatus::Connected,
            hostname: "node-01".to_owned(),
            gpus,
            processes: ProcessList::Listed(gpu_procs),
            host: HostSample {
                procs,
                ..HostSample::default()
            },
        });

        let st = ViewState::default();
        let ctx = RenderCtx::new(&model, &st);
        let txt = build_jobs_panel_lines(&ctx, 72)
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(txt.contains("GPU2") && txt.contains("straggler"), "{txt}");
        assert!(txt.contains("power cap"), "{txt}");

        // Also check full and partial spin-wait diagnostic lines directly.
        let mut spin_job = model.jobs()[0].clone();
        spin_job.stragglers.clear();
        spin_job.spin_wait_gpus = spin_job.gpus.clone();
        let spin_diag = format_job_diagnostic_line(&spin_job).unwrap();
        assert!(spin_diag.contains("spin-wait on GPU 0-3"), "{spin_diag}");
        assert!(spin_diag.contains("waiting on barrier"), "{spin_diag}");

        spin_job.spin_wait_gpus = vec![0, 1];
        let partial_diag = format_job_diagnostic_line(&spin_job).unwrap();
        assert!(
            partial_diag.contains("spin-wait on GPU 0-1"),
            "{partial_diag}"
        );
        assert!(
            partial_diag.contains("waiting while peers run"),
            "{partial_diag}"
        );
    }

    fn build_mixed_straggler_and_mig_model() -> crate::model::Model {
        use crate::model::Model;
        use crate::snapshot::{
            Clocks, DcgmStatus, GpuProcess, GpuSample, HostSample, MigSample, ProcInfo,
            ProcessList, Profiling, Reading, Snapshot, reasons,
        };
        use std::time::{Duration, SystemTime};

        let mut model = Model::new();
        let mk_p = |pid, ppid, user: &str, comm: &str, lr| ProcInfo {
            pid,
            ppid,
            user: Some(user.into()),
            comm: comm.into(),
            local_rank: lr,
            ..ProcInfo::default()
        };
        let mut procs = vec![
            mk_p(80, 1, "alice", "torchrun", None),
            mk_p(99, 1, "bob", "python", None),
        ];
        let mut gprocs = vec![GpuProcess {
            pid: 99,
            gpu_uuid: "GPU-7".into(),
            gpu_instance: Some(0),
            used_bytes: Some(5 << 30),
            share: None,
            ..GpuProcess::default()
        }];
        for i in 0..6_u32 {
            procs.push(mk_p(81 + i, 80, "alice", "python", Some(i)));
            let mut w = mk_p(200 + i, 81 + i, "alice", "pt_data_worker", None);
            w.cpu_cores = 1.5;
            procs.push(w);
            gprocs.push(GpuProcess {
                pid: 81 + i,
                gpu_uuid: format!("GPU-{i}"),
                gpu_instance: None,
                used_bytes: Some(40 << 30),
                share: None,
                ..Default::default()
            });
        }
        let gpus: Vec<GpuSample> = (0..8_u32)
            .map(|i| GpuSample {
                index: i,
                uuid: format!("GPU-{i}"),
                nvml_visible: true,
                mig_enabled: i == 7,
                migs: if i == 7 {
                    vec![MigSample {
                        gpu_instance: 0,
                        profile: "1g.10gb".into(),
                        ..MigSample::default()
                    }]
                } else {
                    Vec::new()
                },
                prof: Profiling {
                    sm_active: Reading::Value(match i {
                        1 => 0.52,
                        5 => 0.0,
                        _ => 0.86,
                    }),
                    tensor: Reading::Value(if i == 5 { 0.0 } else { 0.65 }),
                    ..Profiling::default()
                },
                clocks: Clocks {
                    sm_mhz: Reading::Value(if i == 1 { 1380 } else { 1980 }),
                    sm_max_mhz: Reading::Value(1980),
                    event_reasons: Reading::Value(if i == 1 { reasons::SW_POWER_CAP } else { 0 }),
                    ..Clocks::default()
                },
                ..GpuSample::default()
            })
            .collect();
        model.ingest(Snapshot {
            taken_at: SystemTime::UNIX_EPOCH + Duration::from_secs(1),
            dcgm: DcgmStatus::Connected,
            gpus,
            processes: ProcessList::Listed(gprocs),
            host: HostSample {
                procs,
                ..HostSample::default()
            },
            ..Snapshot::default()
        });
        model
    }

    #[test]
    fn jobs_panel_prioritizes_diagnostics_lists_severe_causes_and_expands_two_job_stragglers() {
        use crate::views::ViewState;

        let model = build_mixed_straggler_and_mig_model();
        let vs = ViewState::default();
        let ctx = RenderCtx::new(&model, &vs);
        let txt = build_jobs_panel_lines(&ctx, 78)
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            txt.contains("\u{25c6} GPU") && txt.contains("rank stalled"),
            "{txt}"
        );
        assert!(
            model
                .why(0)
                .unwrap()
                .peer_note
                .as_deref()
                .is_some_and(|n| n.contains("GPU 5"))
        );

        // Same-cause multi-straggler & two-job spare-row expansion.
        let mut two_model = crate::model::Model::new();
        let mut two_hosts = Vec::new();
        let mut two_gprocs = Vec::new();
        for (root, off) in [(300_u32, 0_u32), (400, 4)] {
            two_hosts.push(crate::snapshot::ProcInfo {
                pid: root,
                ppid: 1,
                comm: "torchrun".into(),
                cmdline: Some("torchrun tp4.py".into()),
                ..Default::default()
            });
            for r in 0..4_u32 {
                two_hosts.push(crate::snapshot::ProcInfo {
                    pid: root + 1 + r,
                    ppid: root,
                    comm: "python".into(),
                    local_rank: Some(r),
                    ..Default::default()
                });
                two_gprocs.push(crate::snapshot::GpuProcess {
                    pid: root + 1 + r,
                    gpu_uuid: format!("GPU-{}", off + r),
                    gpu_instance: None,
                    used_bytes: Some(20 << 30),
                    share: None,
                    ..Default::default()
                });
            }
        }
        let two_gpus: Vec<_> = (0..8_u32)
            .map(|i| crate::snapshot::GpuSample {
                index: i,
                uuid: format!("GPU-{i}"),
                nvml_visible: true,
                prof: crate::snapshot::Profiling {
                    sm_active: crate::snapshot::Reading::Value(if i >= 6 { 0.0 } else { 0.85 }),
                    ..Default::default()
                },
                ..Default::default()
            })
            .collect();
        two_model.ingest(crate::snapshot::Snapshot {
            dcgm: crate::snapshot::DcgmStatus::Connected,
            gpus: two_gpus,
            processes: crate::snapshot::ProcessList::Listed(two_gprocs),
            host: crate::snapshot::HostSample {
                procs: two_hosts,
                ..Default::default()
            },
            ..Default::default()
        });
        let vs6 = ViewState {
            selected_gpu: 6,
            ..ViewState::default()
        };
        let ctx6 = RenderCtx::new(&two_model, &vs6);
        let two_txt = build_jobs_panel_lines(&ctx6, 78)
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            two_txt.contains("GPU6-7 stragglers") && two_txt.contains("rank stalled"),
            "{two_txt}"
        );
    }

    #[test]
    fn overview_optional_media_columns_show_enc_and_dec_only_when_enabled() {
        use crate::cli::Scenario;
        use crate::model::Model;
        use crate::source::Source;
        use crate::source::demo::{DemoConfig, DemoSource};
        use crate::views::{ViewState, render_screen};

        let mut demo = DemoSource::new(DemoConfig {
            scenario: Scenario::Infer,
            gpus: 4,
            mig: true,
        });
        let mut model = Model::new();
        let mut snap = demo.sample().unwrap();
        snap.gpus[2].enc_util = crate::snapshot::Reading::Value(0.35);
        snap.gpus[2].dec_util = crate::snapshot::Reading::Value(0.62);
        model.ingest(snap);

        let default_frame = render_screen(&model, &ViewState::default(), 140, 36);
        let default_txt: String = default_frame
            .lines
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!default_txt.contains("Enc") && !default_txt.contains("Dec"));

        let media_state = ViewState {
            show_media: true,
            ..ViewState::default()
        };
        let media_frame = render_screen(&model, &media_state, 140, 36);
        assert!(media_frame.cuts.is_empty(), "{:?}", media_frame.cuts);
        let media_txt: String = media_frame
            .lines
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            media_txt.contains("Enc")
                && media_txt.contains("Dec")
                && media_txt.contains("35%")
                && media_txt.contains("62%"),
            "{media_txt}"
        );
    }
}
