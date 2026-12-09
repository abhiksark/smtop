// src/views/timeline.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Timeline screen: per-`GPU` metric heat bands, synchronized-idle (`▲`) markers,
//! job-average braille graphs, peak-scaled host lanes, and workload pattern notes.

use ratatui::style::{Modifier, Style};

use crate::layout::{
    TimelineHeights, allocate_timeline, inner_height, inner_width, standard_view_bordered,
    window_start,
};
use crate::model::patterns::{bucket_2s_f32, bucket_2s_f64, bucket_2s_opt_f32};
use crate::model::{GpuState, TimelineMetric};
use crate::ui::{
    CellLine, CellSpan, GraphSeries, HitTarget, MetricHue, Palette, PanelOpts, ScrollThumb,
    TitleSegment, cell_width, ellipsis, exact_span, graph_stack, heat_strip_spans, pad_right,
    time_axis_row, word_wrap,
};
use crate::views::RenderCtx;
use crate::views::format::{round_pct_f32, timeline_metric_hue};

fn section_divider(label: &str, iw: usize, dim_style: Style) -> CellLine {
    if iw == 0 {
        return CellLine::default();
    }
    let lw = cell_width(label);
    if lw >= iw {
        return CellLine::new(vec![exact_span(label, iw, dim_style)]);
    }
    let fill = "\u{2500}".repeat(iw - lw);
    CellLine::new(vec![CellSpan::new(format!("{label}{fill}"), dim_style)])
}

fn format_right_gpu_readout(
    current: Option<f32>,
    buckets: &[Option<f32>],
    right_width: usize,
    pal: &Palette,
) -> Vec<CellSpan> {
    if right_width == 0 {
        return Vec::new();
    }
    let dim_style = Style::new().fg(pal.dim);
    let text_style = Style::new().fg(pal.text);

    let mut sum = 0.0_f32;
    let mut count = 0.0_f32;
    for val in buckets.iter().flatten().copied() {
        if val.is_finite() {
            sum += val;
            count += 1.0;
        }
    }
    let avg = (count > 0.0).then(|| sum / count);

    if let (Some(cur), Some(mean)) = (current.filter(|v| v.is_finite()), avg)
        && right_width >= 14
    {
        let cur_pct = round_pct_f32(cur);
        let avg_pct = round_pct_f32(mean);
        let extra = right_width - 14;
        let mut spans = vec![
            CellSpan::new(format!("  {cur_pct:>3}"), text_style),
            CellSpan::new(format!("%  avg{avg_pct:>3}"), dim_style),
        ];
        if extra > 0 {
            spans.push(CellSpan::blank(extra));
        }
        return spans;
    }

    vec![CellSpan::new(
        pad_right("    \u{2013}", right_width),
        dim_style,
    )]
}

fn render_host_lanes(
    ctx: &RenderCtx<'_>,
    cw: usize,
    lab: usize,
    right: usize,
    iw: usize,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let dim_style = Style::new().fg(pal.dim);
    let text_style = Style::new().fg(pal.text);
    let hdr = if iw >= 42 {
        " host \u{b7} each lane scaled to its own peak "
    } else {
        " host \u{b7} peak-scaled "
    };

    let hh = ctx.model.host_history();
    let cpu_buckets = bucket_2s_f32(&hh.cpu_busy, cw);
    #[expect(clippy::cast_possible_truncation)]
    let write_buckets: Vec<Option<f32>> = bucket_2s_f64(&hh.disk_write_bytes_per_s, cw)
        .into_iter()
        .map(|o| o.map(|v| (v.max(0.0) / 1.0e9) as f32))
        .collect();
    #[expect(clippy::cast_possible_truncation)]
    let read_buckets: Vec<Option<f32>> = bucket_2s_f64(&hh.disk_read_bytes_per_s, cw)
        .into_iter()
        .map(|o| o.map(|v| (v.max(0.0) / 1.0e9) as f32))
        .collect();
    #[expect(clippy::cast_possible_truncation)]
    let nic_buckets: Vec<Option<f32>> = bucket_2s_f64(&hh.nic_total_bytes_per_s, cw)
        .into_iter()
        .map(|o| o.map(|v| (v.max(0.0) / 1.0e9) as f32))
        .collect();

    let cpu_now = hh.cpu_busy.latest().copied().map_or_else(
        || "\u{2013}".to_owned(),
        |v| format!("{}%", round_pct_f32(v)),
    );
    let write_now = hh.disk_write_bytes_per_s.latest().copied().map_or_else(
        || "\u{2013}".to_owned(),
        |v| format!("{:.1} GB/s", v.max(0.0) / 1.0e9),
    );
    let read_now = hh.disk_read_bytes_per_s.latest().copied().map_or_else(
        || "\u{2013}".to_owned(),
        |v| format!("{:.1} GB/s", v.max(0.0) / 1.0e9),
    );
    let nic_now = hh.nic_total_bytes_per_s.latest().copied().map_or_else(
        || "\u{2013}".to_owned(),
        |v| format!("{:.1} GB/s", v.max(0.0) / 1.0e9),
    );

    let lanes = [
        ("CPU", "cpu", MetricHue::Cpu, cpu_buckets, cpu_now),
        ("disk w", "dw", MetricHue::Disk, write_buckets, write_now),
        ("disk r", "dr", MetricHue::Disk, read_buckets, read_now),
        ("NIC", "nic", MetricHue::Nic, nic_buckets, nic_now),
    ];

    let mut rows = Vec::with_capacity(5);
    rows.push(section_divider(hdr, iw, dim_style));

    for (long_name, short_name, hue, buckets, now_txt) in lanes {
        let peak = buckets
            .iter()
            .flatten()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.001_f32, f32::max);
        let scaled: Vec<Option<f32>> = buckets
            .into_iter()
            .map(|o| o.map(|v| (v / peak).clamp(0.0, 1.0)))
            .collect();
        let strip = heat_strip_spans(&scaled, ctx.state.scheme, ctx.state.depth, hue);

        let left_lbl = if lab >= 9 {
            format!("  {long_name}")
        } else {
            format!(" {short_name}")
        };
        let mut spans = Vec::with_capacity(2 + strip.spans.len());
        spans.push(exact_span(&left_lbl, lab, text_style));
        spans.extend(strip.spans);
        if right > 0 {
            spans.push(exact_span(&format!("  {now_txt}"), right, dim_style));
        }
        rows.push(CellLine::new(spans));
    }

    rows
}

fn render_avg_graphs(
    ctx: &RenderCtx<'_>,
    active_metric: TimelineMetric,
    has_nvlink: bool,
    cw: usize,
    avg_rows: usize,
    lab: usize,
    iw: usize,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let dim_style = Style::new().fg(pal.dim);
    let followed = ctx.model.followed_gpus(ctx.selected_gpu);
    let has_job = ctx.model.job_for_gpu(ctx.selected_gpu).is_some();

    let hdr = if has_job && followed.len() > 1 {
        format!(" average of the job's {} GPUs ", followed.len())
    } else if followed.len() > 1 {
        format!(" average of all {} GPUs ", followed.len())
    } else if let Some(&g0) = followed.first() {
        format!(" GPU {g0} ")
    } else {
        " average ".to_owned()
    };

    let mut ordered_metrics = Vec::with_capacity(5);
    ordered_metrics.push(active_metric);
    for m in TimelineMetric::ALL {
        if m != active_metric && (has_nvlink || m != TimelineMetric::Nvlink) {
            ordered_metrics.push(m);
        }
    }

    let samples = cw.saturating_mul(2).max(1);
    let mut backing: Vec<(String, Vec<f32>, MetricHue, String)> =
        Vec::with_capacity(ordered_metrics.len());
    for m in ordered_metrics {
        let raw = ctx.model.job_average_history(ctx.selected_gpu, m, samples);
        let rd = raw.last().copied().flatten().map_or_else(
            || "  \u{2013}".to_owned(),
            |v| format!("{:>3}%", round_pct_f32(v)),
        );
        let vals: Vec<f32> = raw
            .into_iter()
            .map(|x| x.unwrap_or(0.0).clamp(0.0, 1.0))
            .collect();
        let label = if lab >= 9 {
            m.label()
                .strip_suffix(" active")
                .unwrap_or(m.label())
                .to_owned()
        } else {
            m.short_label().to_owned()
        };
        backing.push((label, vals, timeline_metric_hue(m), rd));
    }

    let series: Vec<GraphSeries<'_>> = backing
        .iter()
        .map(|(name, vals, hue, rd)| GraphSeries::new(name, vals, *hue, rd))
        .collect();

    let mut out = Vec::with_capacity(avg_rows);
    out.push(section_divider(&hdr, iw, dim_style));
    let graph_lines = graph_stack(
        &series,
        cw,
        avg_rows.saturating_sub(1),
        lab,
        ctx.state.scheme,
        ctx.state.depth,
    );
    out.extend(graph_lines);
    out
}

fn push_gpu_heat_bands(
    ctx: &RenderCtx<'_>,
    gpus: &[GpuState],
    active_metric: TimelineMetric,
    tl: TimelineHeights,
    st: usize,
    (lab, cw, right): (usize, usize, usize),
    rows: &mut Vec<CellLine>,
) {
    let pal = ctx.palette;
    let active_hue = timeline_metric_hue(active_metric);
    let text_style = Style::new().fg(pal.text);
    let bright_bold = Style::new().fg(pal.bright).add_modifier(Modifier::BOLD);

    for gpu in gpus.iter().skip(st).take(tl.visible_gpus) {
        let on = gpu.index == ctx.selected_gpu;
        let ring = gpu.history.metric(active_metric);
        let buckets = bucket_2s_opt_f32(ring, cw);
        let strip = heat_strip_spans(&buckets, ctx.state.scheme, ctx.state.depth, active_hue);
        let cur = ring.latest().copied().flatten();
        let right_spans = format_right_gpu_readout(cur, &buckets, right, &pal);

        for r in 0..tl.gpu_row_height {
            let left_txt = if r == 0 {
                let pfx = if on { " \u{25b8}" } else { "  " };
                if lab >= 9 {
                    format!("{pfx} GPU {}", gpu.index)
                } else {
                    format!("{pfx} {}", gpu.index)
                }
            } else {
                String::new()
            };
            let left_span = exact_span(&left_txt, lab, if on { bright_bold } else { text_style })
                .with_target(HitTarget::GpuRow(gpu.index));

            let mut spans = Vec::with_capacity(2 + strip.spans.len() + right_spans.len());
            spans.push(left_span);
            spans.extend(strip.spans.iter().cloned());
            if right > 0 {
                if r == 0 {
                    spans.extend(right_spans.iter().cloned());
                } else {
                    spans.push(CellSpan::blank(right));
                }
            }
            rows.push(CellLine::new(spans));
        }
    }
}

fn build_timeline_title(
    gpus: &[GpuState],
    active_metric: TimelineMetric,
    has_nvlink: bool,
    st: usize,
    visible_gpus: usize,
    pal: &Palette,
) -> Vec<TitleSegment> {
    let dim_style = Style::new().fg(pal.dim);
    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    let bright_bold = Style::new().fg(pal.bright).add_modifier(Modifier::BOLD);
    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);

    let mut title = vec![
        TitleSegment::keep("timeline", title_bold),
        TitleSegment::keep(" ", dim_style),
    ];

    for (idx, m) in TimelineMetric::ALL.iter().copied().enumerate() {
        if m == TimelineMetric::Nvlink && !has_nvlink {
            continue;
        }
        let is_on = m == active_metric;
        let target = HitTarget::TimelineMetric(u8::try_from(idx).unwrap_or(0));
        if is_on {
            title.push(
                TitleSegment::keep(format!(" {} (m)", m.label()), bright_bold).with_target(target),
            );
        } else {
            title.push(
                TitleSegment::droppable(format!(" {}", m.label()), dim_style, 3)
                    .with_target(target),
            );
        }
    }
    title.push(TitleSegment::droppable(
        " \u{b7} 1 column = 2 s",
        dim_style,
        2,
    ));
    let gpu_count = gpus.len();
    if visible_gpus < gpu_count && visible_gpus > 0 {
        let last_gpu = gpus
            .get(st + visible_gpus - 1)
            .map_or(st + visible_gpus - 1, |g| g.index as usize);
        let first_gpu = gpus.get(st).map_or(st, |g| g.index as usize);
        title.push(TitleSegment::keep(
            format!(" \u{b7} GPU {first_gpu}-{last_gpu} of {gpu_count}"),
            accent_bold,
        ));
    }
    title
}

/// Renders the timeline view of `body_height` rows and `width` columns.
pub(crate) fn render_timeline(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    body_height: usize,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let has_nvlink = ctx.model.has_nvlink();
    let active_metric = if !has_nvlink && ctx.state.timeline_metric == TimelineMetric::Nvlink {
        TimelineMetric::SmActive
    } else {
        ctx.state.timeline_metric
    };

    let bordered = standard_view_bordered(width, body_height);
    let iw = inner_width(width, bordered);
    let ih = inner_height(body_height, bordered);
    let lab = (if iw >= 60 { 9 } else { 5 }).min(iw);
    let right = if iw >= 80 { 14 } else { 0 };
    let cw = iw.saturating_sub(lab + right);

    let report = ctx.model.timeline(ctx.selected_gpu, cw);
    let has_markers = report.sync_idle.iter().any(|&x| x);
    let note_wrap_w = iw.saturating_sub(3);
    let note_lines = report
        .note
        .as_ref()
        .map_or_else(Vec::new, |n| word_wrap(&n.text, note_wrap_w));

    let gpus = ctx.model.gpus();
    let gpu_count = gpus.len();
    let tl = allocate_timeline(width, body_height, gpu_count, has_markers, note_lines.len());
    let sel_pos = ctx.selected_gpu_state().map_or(0, |(pos, _)| pos);
    let st = window_start(gpu_count, tl.visible_gpus, sel_pos);

    let dim_style = Style::new().fg(pal.dim);
    let text_style = Style::new().fg(pal.text);
    let warn_style = Style::new().fg(pal.warn);

    let mut rows = Vec::with_capacity(ih);
    if ih > 0 {
        let mut axis_spans = vec![CellSpan::blank(lab), time_axis_row(cw, dim_style)];
        if right > 0 {
            axis_spans.push(CellSpan::blank(right));
        }
        rows.push(CellLine::new(axis_spans));

        push_gpu_heat_bands(
            ctx,
            gpus,
            active_metric,
            tl,
            st,
            (lab, cw, right),
            &mut rows,
        );

        if tl.idle_marker_row > 0 {
            let markers: String = report
                .sync_idle
                .iter()
                .map(|&x| if x { '\u{25b2}' } else { ' ' })
                .collect();
            rows.push(CellLine::new(vec![
                CellSpan::blank(lab),
                CellSpan::new(markers, warn_style),
            ]));
        }

        if tl.avg_graphs_rows > 0 {
            rows.extend(render_avg_graphs(
                ctx,
                active_metric,
                has_nvlink,
                cw,
                tl.avg_graphs_rows,
                lab,
                iw,
            ));
        }

        if tl.host_lanes_rows > 0 {
            rows.extend(render_host_lanes(ctx, cw, lab, right, iw));
        }

        if tl.gap_row > 0 {
            rows.push(CellLine::default());
        }

        for (i, line_txt) in note_lines.iter().take(tl.note_rows).enumerate() {
            let prefix = if i == 0 { " \u{25b2} " } else { "   " };
            let body = if i + 1 == tl.note_rows && tl.note_rows < note_lines.len() {
                ellipsis(&format!("{line_txt} \u{2026}"), note_wrap_w)
            } else {
                line_txt.clone()
            };
            rows.push(CellLine::new(vec![
                CellSpan::new(prefix, warn_style),
                exact_span(&body, note_wrap_w, text_style),
            ]));
        }
    }

    let title = build_timeline_title(gpus, active_metric, has_nvlink, st, tl.visible_gpus, &pal);
    let opts = PanelOpts::from_palette(&pal, tl.bordered).with_scroll(ScrollThumb::new(
        st,
        tl.visible_gpus,
        gpu_count,
    ));
    ctx.panel_box(&title, &rows, width, body_height, opts)
}
