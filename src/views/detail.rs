// src/views/detail.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Single-`GPU` deep-dive view: 4–5 stacked metric history graphs, clocks/pipes/health
//! panels (or compact summaries), and active process attribution.

use ratatui::style::{Modifier, Style};

use crate::layout::{DetailInfoMode, allocate_detail, inner_height, inner_width};
use crate::model::{GpuState, Model};
use crate::snapshot::{ProcessList, Reading, reasons};
use crate::ui::{
    CellLine, CellSpan, MetricHue, Palette, PanelOpts, TitleSegment, Tone, braille_graph,
    exact_span, pad_right, styled_bar,
};
use crate::views::RenderCtx;
use crate::views::format::{
    GIB_F64, compact_bdf, hint_tone_to_ui, ring_tail_f32, round_pct_f32, shorten_gpu_model,
};

struct DetailSeries {
    name: &'static str,
    short: &'static str,
    hue: MetricHue,
    values: Vec<f32>,
    current: Option<f32>,
    sub: String,
    warn: bool,
}

fn is_power_throttled(gpu: &GpuState) -> bool {
    let active_bit =
        (gpu.latest.clocks.event_reasons.value().unwrap_or(0) & reasons::SW_POWER_CAP) != 0;
    active_bit || gpu.medians.power_cap_flag
}

fn lookup_numa_node(model: &Model, pci_bus_id: &str) -> Option<u32> {
    if pci_bus_id.is_empty() {
        return None;
    }
    let snap = model.latest_snapshot()?;
    let norm = compact_bdf(pci_bus_id);
    snap.host
        .topology
        .gpus
        .iter()
        .find(|e| e.id == pci_bus_id || compact_bdf(&e.id) == norm)
        .and_then(|e| e.numa_node)
}

fn format_tensor_sub(gpu: &GpuState, wide: bool) -> String {
    let hmma = gpu.latest.prof.tensor_hmma.value().map(round_pct_f32);
    let imma = gpu.latest.prof.tensor_imma.value().map(round_pct_f32);
    let fp8 = gpu.capacity.tensor_fp8_or_other.map(round_pct_f32);

    if let Some(fp8_pct) = fp8 {
        if !wide {
            return format!("FP8+ {fp8_pct}%");
        }
        let h_val = hmma.unwrap_or(0);
        let i_val = imma.unwrap_or(0);
        return if i_val == 0 {
            format!("HMMA {h_val} \u{b7} FP8+ {fp8_pct}")
        } else if h_val == 0 {
            format!("IMMA {i_val} \u{b7} FP8+ {fp8_pct}")
        } else {
            format!("HM{h_val} IM{i_val} FP8+{fp8_pct}")
        };
    }

    if hmma.is_none() && imma.is_none() {
        return "HMMA \u{2013}".to_owned();
    }
    let h_str = hmma.map_or_else(|| "\u{2013}".to_owned(), |v| v.to_string());
    let i_str = imma.map_or_else(|| "\u{2013}".to_owned(), |v| v.to_string());
    if wide {
        format!("HMMA {h_str} \u{b7} IMMA {i_str}")
    } else {
        format!("HMMA {h_str}")
    }
}

fn build_detail_series(
    gpu: &GpuState,
    show_nvlink: bool,
    graph_width: usize,
    wide_label: bool,
) -> Vec<DetailSeries> {
    let samples = graph_width.saturating_mul(2);
    let mut out = Vec::with_capacity(if show_nvlink { 5 } else { 4 });

    let occ_sub = match gpu.latest.prof.sm_occupancy.value() {
        Some(occ) if wide_label => format!("occupancy {}%", round_pct_f32(occ)),
        Some(occ) => format!("occ {}%", round_pct_f32(occ)),
        None if wide_label => "occupancy \u{2013}".to_owned(),
        None => "occ \u{2013}".to_owned(),
    };
    out.push(DetailSeries {
        name: "SM active",
        short: "SM",
        hue: MetricHue::Sm,
        values: ring_tail_f32(&gpu.history.sm_active, samples),
        current: gpu.latest.prof.sm_active.value(),
        sub: occ_sub,
        warn: false,
    });

    out.push(DetailSeries {
        name: "Tensor",
        short: "Tensor",
        hue: MetricHue::Tensor,
        values: ring_tail_f32(&gpu.history.tensor_active, samples),
        current: gpu.latest.prof.tensor.value(),
        sub: format_tensor_sub(gpu, wide_label),
        warn: false,
    });

    let hbm_sub = match (
        gpu.capacity.approx_hbm_bytes_per_s,
        gpu.capacity.hbm_peak_bytes_per_s,
    ) {
        (Some(approx), Some(peak)) if wide_label => {
            format!(
                "\u{2248} {:.2} of {:.2} TB/s",
                approx / 1.0e12,
                peak / 1.0e12
            )
        }
        (Some(approx), Some(_)) => format!("\u{2248} {:.2} TB/s", approx / 1.0e12),
        (None, Some(peak)) if wide_label => format!("peak {:.2} TB/s", peak / 1.0e12),
        _ => "\u{2013}".to_owned(),
    };
    out.push(DetailSeries {
        name: "HBM bw",
        short: "HBM",
        hue: MetricHue::Dram,
        values: ring_tail_f32(&gpu.history.dram_active, samples),
        current: gpu.latest.prof.dram.value(),
        sub: hbm_sub,
        warn: false,
    });

    if show_nvlink {
        let nv_sub = match (
            gpu.latest.nvlink_tx_bytes_per_s.value(),
            gpu.capacity.nvlink_capacity_bytes_per_s,
        ) {
            (Some(tx), Some(cap)) if wide_label => {
                format!("{:.0} of {:.0} GB/s", tx / 1.0e9, cap / 1.0e9)
            }
            (Some(tx), Some(_)) => format!("{:.0} GB/s", tx / 1.0e9),
            (Some(tx), None) => format!("{:.1} GB/s", tx / 1.0e9),
            (None, _) => "\u{2013}".to_owned(),
        };
        out.push(DetailSeries {
            name: "NVLink tx",
            short: "NVLink",
            hue: MetricHue::Nvlink,
            values: ring_tail_f32(&gpu.history.nvlink_tx_util, samples),
            current: gpu.history.nvlink_tx_util.latest().copied().flatten(),
            sub: nv_sub,
            warn: false,
        });
    }

    let pwr_sub = match (gpu.latest.power_w.value(), gpu.latest.power_limit_w.value()) {
        (Some(p), Some(lim)) if wide_label => format!("{p:.0} of {lim:.0} W"),
        (Some(p), _) => format!("{p:.0} W"),
        (None, _) => "\u{2013}".to_owned(),
    };
    out.push(DetailSeries {
        name: "Power",
        short: "Power",
        hue: MetricHue::Power,
        values: ring_tail_f32(&gpu.history.power_util, samples),
        current: gpu.history.power_util.latest().copied().flatten(),
        sub: pwr_sub,
        warn: is_power_throttled(gpu),
    });

    out
}

fn render_graphs_box(
    ctx: &mut RenderCtx<'_>,
    gpu: &GpuState,
    width: usize,
    box_height: usize,
    bordered: bool,
    series_heights: &[usize],
    show_nvlink: bool,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let iw = inner_width(width, bordered);
    let ih = inner_height(box_height, bordered);
    let lw = (if iw >= 70 { 22 } else { 13 }).min(iw);
    let gw = iw.saturating_sub(lw);
    let wide_label = lw >= 22;

    let entries = build_detail_series(gpu, show_nvlink, gw, wide_label);
    let text_style = Style::new().fg(pal.text);
    let dim_style = Style::new().fg(pal.dim);
    let bright_bold = Style::new().fg(pal.bright).add_modifier(Modifier::BOLD);
    let warn_style = Style::new().fg(pal.warn);
    let warn_bold = warn_style.add_modifier(Modifier::BOLD);

    let mut lines = Vec::with_capacity(ih);
    for (entry, &gh) in entries.iter().zip(series_heights.iter()) {
        if gh == 0 {
            continue;
        }
        let g_lines = braille_graph(
            &entry.values,
            gw,
            gh,
            ctx.state.scheme,
            ctx.state.depth,
            entry.hue,
        );
        for (r, g_line) in g_lines.into_iter().enumerate() {
            let mut spans = Vec::with_capacity(4 + g_line.spans.len());
            if r == 0 && lw >= 7 {
                let label_txt = format!(" {}", if wide_label { entry.name } else { entry.short });
                spans.push(exact_span(&label_txt, lw - 5, text_style));
                if let Some(cur) = entry.current.filter(|v| v.is_finite()) {
                    let num_style = if entry.warn { warn_bold } else { bright_bold };
                    let pct_style = if entry.warn { warn_style } else { dim_style };
                    spans.push(CellSpan::new(
                        format!("{:>3}", round_pct_f32(cur)),
                        num_style,
                    ));
                    spans.push(CellSpan::new("%", pct_style));
                } else {
                    spans.push(CellSpan::new("   \u{2013}", dim_style));
                }
                spans.push(CellSpan::blank(1));
            } else if r == 0 {
                spans.push(exact_span(entry.short, lw, text_style));
            } else if r == 1 && lw >= 2 {
                let sub_style = if entry.warn { warn_style } else { dim_style };
                spans.push(exact_span(&format!(" {}", entry.sub), lw - 1, sub_style));
                spans.push(CellSpan::blank(1));
            } else if lw > 0 {
                spans.push(CellSpan::blank(lw));
            }
            spans.extend(g_line.spans);
            lines.push(CellLine::new(spans));
        }
    }

    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    let hint_fg = pal.tone(hint_tone_to_ui(gpu.hint.tone));
    let hint_bold = Style::new().fg(hint_fg).add_modifier(Modifier::BOLD);

    let mut title = vec![TitleSegment::keep(format!("gpu {}", gpu.index), title_bold)];
    if !gpu.latest.name.trim().is_empty() {
        let (med, _) = shorten_gpu_model(&gpu.latest.name);
        title.push(TitleSegment::droppable(
            format!(" \u{b7} {med}"),
            dim_style,
            3,
        ));
    }
    if !gpu.latest.pci_bus_id.trim().is_empty() {
        let bdf = compact_bdf(&gpu.latest.pci_bus_id);
        title.push(TitleSegment::droppable(
            format!(" \u{b7} {bdf}"),
            dim_style,
            5,
        ));
    }
    if let Some(numa) = lookup_numa_node(ctx.model, &gpu.latest.pci_bus_id) {
        title.push(TitleSegment::droppable(
            format!(" \u{b7} NUMA {numa}"),
            dim_style,
            4,
        ));
    }
    title.push(TitleSegment::droppable(" \u{b7} hint:", dim_style, 2));
    title.push(TitleSegment::droppable(
        format!(" {}", gpu.hint.label),
        hint_bold,
        1,
    ));

    ctx.panel_box(
        &title,
        &lines,
        width,
        box_height,
        PanelOpts::from_palette(&pal, bordered),
    )
}

fn dot_spans(active: bool, label: &str, trailing_spaces: usize, pal: &Palette) -> Vec<CellSpan> {
    let style = Style::new().fg(if active { pal.warn } else { pal.dim });
    let sym = if active { "\u{25cf}" } else { "\u{25cb}" };
    vec![
        CellSpan::new(sym, style),
        CellSpan::new(format!(" {label}{}", " ".repeat(trailing_spaces)), style),
    ]
}

fn build_meter_limit_line(
    prefix: &str,
    current: Option<f32>,
    limit: Option<f32>,
    unit: &str,
    hue: MetricHue,
    thr_tone: Tone,
    ctx: &RenderCtx<'_>,
) -> CellLine {
    let pal = ctx.palette;
    let text_style = Style::new().fg(pal.text);
    let dim_style = Style::new().fg(pal.dim);
    let val_style = if thr_tone == Tone::Warn {
        Style::new().fg(pal.warn)
    } else {
        text_style
    };

    match (current, limit) {
        (Some(cur), Some(lim)) if lim > 0.0 => {
            let bar = styled_bar(
                cur / lim,
                6,
                ctx.state.scheme,
                ctx.state.depth,
                hue,
                thr_tone,
            );
            CellLine::new(vec![
                CellSpan::new(prefix, text_style),
                bar,
                CellSpan::new(format!(" {cur:.0}"), val_style),
                CellSpan::new(format!("/{lim:.0} {unit}"), dim_style),
            ])
        }
        (Some(cur), _) => CellLine::new(vec![
            CellSpan::new(prefix, text_style),
            CellSpan::new(format!("{cur:.0}"), val_style),
            CellSpan::new(format!(" {unit}"), dim_style),
        ]),
        (None, _) => CellLine::new(vec![
            CellSpan::new(prefix, text_style),
            CellSpan::new("\u{2013}", dim_style),
        ]),
    }
}

#[expect(clippy::cast_precision_loss)]
fn build_clocks_panel_lines(ctx: &RenderCtx<'_>, gpu: &GpuState, iw: usize) -> Vec<CellLine> {
    let pal = ctx.palette;
    let dim_style = Style::new().fg(pal.dim);
    let warn_style = Style::new().fg(pal.warn);

    let reasons_mask = gpu.latest.clocks.event_reasons.value().unwrap_or(0);
    let pcap_now = (reasons_mask & reasons::SW_POWER_CAP) != 0;
    let thermal_now = (reasons_mask & (reasons::SW_THERMAL | reasons::HW_THERMAL)) != 0
        || gpu.throttle_last_min.thermal;
    let hw_slow_now = (reasons_mask & (reasons::HW_SLOWDOWN | reasons::HW_POWER_BRAKE)) != 0
        || gpu.throttle_last_min.hw_slowdown;
    let pcap_any = pcap_now || gpu.throttle_last_min.power_cap_fraction > 0.01;
    let thr_tone = if pcap_now || thermal_now || hw_slow_now {
        Tone::Warn
    } else {
        Tone::Text
    };

    let clk_line = build_meter_limit_line(
        " SM clk ",
        gpu.latest.clocks.sm_mhz.value().map(|v| v as f32),
        gpu.latest.clocks.sm_max_mhz.value().map(|v| v as f32),
        "MHz",
        MetricHue::Clock,
        thr_tone,
        ctx,
    );
    let pwr_line = build_meter_limit_line(
        " power  ",
        gpu.latest.power_w.value(),
        gpu.latest.power_limit_w.value(),
        "W",
        MetricHue::Power,
        thr_tone,
        ctx,
    );

    let mut pcap_spans = vec![CellSpan::plain(" ")];
    pcap_spans.extend(dot_spans(pcap_any, "power cap", 2, &pal));
    if pcap_any {
        let pct = round_pct_f32(gpu.throttle_last_min.power_cap_fraction).max(u32::from(pcap_now));
        let room = iw.saturating_sub(14);
        if room > 0 {
            pcap_spans.push(exact_span(&format!("{pct}% of last min"), room, warn_style));
        }
    }

    let mut other_spans = vec![CellSpan::plain(" ")];
    other_spans.extend(dot_spans(thermal_now, "thermal", 2, &pal));
    other_spans.extend(dot_spans(hw_slow_now, "HW slowdown", 0, &pal));

    vec![
        clk_line,
        pwr_line,
        CellLine::default(),
        CellLine::new(vec![CellSpan::new(" clocks cut by", dim_style)]),
        CellLine::new(pcap_spans),
        CellLine::new(other_spans),
    ]
}

fn select_pipe_entries(
    gpu: &GpuState,
    show_media: bool,
) -> Vec<(&'static str, Reading<f32>, MetricHue)> {
    let p = &gpu.latest.prof;
    let mut items = vec![
        ("HMMA", p.tensor_hmma, MetricHue::Tensor),
        ("IMMA", p.tensor_imma, MetricHue::Tensor),
        ("DFMA", p.tensor_dfma, MetricHue::Tensor),
    ];
    if let Some(fp8) = gpu.capacity.tensor_fp8_or_other {
        items.push(("FP8+", Reading::Value(fp8), MetricHue::Tensor));
    }
    items.extend([
        ("FP16", p.fp16, MetricHue::Sm),
        ("FP32", p.fp32, MetricHue::Sm),
        ("FP64", p.fp64, MetricHue::Sm),
        ("INT", p.int, MetricHue::Sm),
    ]);
    if show_media {
        items.push(("NVENC", gpu.latest.enc_util, MetricHue::Media));
        items.push(("NVDEC", gpu.latest.dec_util, MetricHue::Media));
    }

    let drop_candidates = ["DFMA", "FP64", "IMMA", "INT", "FP16"];
    while items.len() > 7 {
        let fallback = if show_media {
            items.len().saturating_sub(3)
        } else {
            items.len() - 1
        };
        let drop_pos = drop_candidates
            .iter()
            .find_map(|&cand| {
                items
                    .iter()
                    .position(|(name, r, _)| *name == cand && r.value().unwrap_or(0.0) <= 0.005)
            })
            .unwrap_or(fallback);
        items.remove(drop_pos);
    }
    items
}

fn build_pipes_panel_lines(ctx: &RenderCtx<'_>, gpu: &GpuState, iw: usize) -> Vec<CellLine> {
    let pal = ctx.palette;
    let text_style = Style::new().fg(pal.text);
    let dim_style = Style::new().fg(pal.dim);
    let bar_w = iw.saturating_sub(12);

    select_pipe_entries(gpu, ctx.state.show_media)
        .into_iter()
        .map(|(name, reading, hue)| {
            let label = CellSpan::new(format!(" {}", pad_right(name, 6)), text_style);
            if let Some(val) = reading.value().filter(|v| v.is_finite()) {
                let bar = styled_bar(
                    val,
                    bar_w,
                    ctx.state.scheme,
                    ctx.state.depth,
                    hue,
                    Tone::Text,
                );
                let pct = round_pct_f32(val);
                CellLine::new(vec![
                    label,
                    bar,
                    CellSpan::new(format!(" {pct:>3}"), text_style),
                    CellSpan::new("%", dim_style),
                ])
            } else {
                let rest = iw.saturating_sub(7);
                CellLine::new(vec![label, exact_span(" \u{2013}", rest, dim_style)])
            }
        })
        .collect()
}

fn build_temp_health_line(gpu: &GpuState, pal: &Palette) -> CellLine {
    let text_style = Style::new().fg(pal.text);
    let dim_style = Style::new().fg(pal.dim);
    let warn_style = Style::new().fg(pal.warn);
    let bad_style = Style::new().fg(pal.bad);

    let mut spans = vec![CellSpan::new(" temp   ", text_style)];
    if let Some(gt) = gpu.latest.gpu_temp_c.value().filter(|v| v.is_finite()) {
        #[expect(clippy::cast_possible_truncation)]
        let deg = gt.round() as i32;
        let fg = if deg >= 85 {
            bad_style
        } else if deg >= 80 {
            warn_style
        } else {
            text_style
        };
        spans.push(CellSpan::new(deg.to_string(), fg));
        spans.push(CellSpan::new("\u{b0} GPU", dim_style));
    } else {
        spans.push(CellSpan::new("\u{2013} GPU", dim_style));
    }
    if let Some(mt) = gpu.latest.mem_temp_c.value().filter(|v| v.is_finite()) {
        #[expect(clippy::cast_possible_truncation)]
        let mdeg = mt.round() as i32;
        spans.push(CellSpan::new(" \u{b7} ", dim_style));
        spans.push(CellSpan::new(mdeg.to_string(), text_style));
        spans.push(CellSpan::new("\u{b0} HBM", dim_style));
    }
    CellLine::new(spans)
}

fn format_ecc_and_rows_health(gpu: &GpuState, pal: &Palette) -> ((String, Style), (String, Style)) {
    let dim_style = Style::new().fg(pal.dim);
    let warn_style = Style::new().fg(pal.warn);
    let bad_style = Style::new().fg(pal.bad);

    let ecc = match (
        gpu.latest.health.ecc_sbe_total.value(),
        gpu.latest.health.ecc_dbe_total.value(),
    ) {
        (None, None) => ("\u{2013}".to_owned(), dim_style),
        (sbe, dbe) => {
            let s = sbe.unwrap_or(0);
            let d = dbe.unwrap_or(0);
            let st = if d > 0 {
                bad_style
            } else if s > 0 {
                warn_style
            } else {
                dim_style
            };
            (format!("{s} corr \u{b7} {d} uncorr"), st)
        }
    };

    let rows = if gpu.latest.health.row_remap_failure.value() == Some(true) {
        ("remap failed".to_owned(), bad_style)
    } else if gpu.latest.health.retired_pages_pending.value() == Some(true) {
        ("retired pages pending".to_owned(), warn_style)
    } else if let Some(remapped) = gpu
        .latest
        .health
        .remapped_rows_uncorrectable
        .value()
        .filter(|&n| n > 0)
    {
        (format!("{remapped} remapped"), warn_style)
    } else if gpu
        .latest
        .health
        .remapped_rows_uncorrectable
        .value()
        .is_some()
        || gpu.latest.health.retired_pages_pending.value().is_some()
    {
        ("0 remaps pending".to_owned(), dim_style)
    } else {
        ("\u{2013}".to_owned(), dim_style)
    };

    (ecc, rows)
}

fn pcie_cap_for_sample(gpu: &crate::snapshot::GpuSample) -> Option<f64> {
    let gn = gpu.health.pcie_gen.value()?;
    let wd = gpu.health.pcie_width.value()?;
    crate::model::capacity::pcie_capacity_bytes_per_s(gn, wd)
}

fn build_health_panel_lines(
    model: &Model,
    gpu: &GpuState,
    show_nvlink: bool,
    iw: usize,
    pal: &Palette,
) -> Vec<CellLine> {
    let text_style = Style::new().fg(pal.text);
    let dim_style = Style::new().fg(pal.dim);
    let warn_style = Style::new().fg(pal.warn);
    let bad_style = Style::new().fg(pal.bad);
    let bad_bold = bad_style.add_modifier(Modifier::BOLD);
    let val_w = iw.saturating_sub(8);

    let temp_line = build_temp_health_line(gpu, pal);
    let ((ecc_txt, ecc_st), (rows_txt, rows_st)) = format_ecc_and_rows_health(gpu, pal);

    let (xid_txt, xid_st) = if let Some(code) = gpu.session_xid {
        (format!("XID {code} this session"), bad_style)
    } else if let Some(base) = gpu.baseline_xid {
        (format!("none (prior XID {base})"), dim_style)
    } else {
        ("none this session".to_owned(), dim_style)
    };

    let peer_max_pcie = model
        .gpus()
        .iter()
        .filter_map(|g| pcie_cap_for_sample(&g.latest))
        .fold(0.0_f64, f64::max);
    let pcie_degraded = pcie_cap_for_sample(&gpu.latest)
        .is_some_and(|cap| peer_max_pcie > 0.0 && cap * 1.5 < peer_max_pcie);

    let (pcie_txt, pcie_st) = match (
        gpu.latest.health.pcie_gen.value(),
        gpu.latest.health.pcie_width.value(),
    ) {
        (Some(g), Some(w)) => {
            let repl = gpu.latest.health.pcie_replays.value().unwrap_or(0);
            if repl > 0 {
                (
                    format!("Gen{g} x{w} \u{b7} {repl} repl"),
                    if repl >= 10 || pcie_degraded {
                        warn_style
                    } else {
                        dim_style
                    },
                )
            } else if pcie_degraded {
                (format!("Gen{g} x{w} \u{b7} degraded"), warn_style)
            } else {
                (format!("Gen{g} x{w} \u{2713}"), dim_style)
            }
        }
        _ => ("\u{2013}".to_owned(), dim_style),
    };

    let nvlink_txt = if !show_nvlink {
        "none".to_owned()
    } else if let Some(active) = gpu.capacity.resolved.nvlink_active_links {
        let total = u32::try_from(gpu.latest.links.len())
            .unwrap_or(active)
            .max(active);
        format!("{active}/{total} up")
    } else if !gpu.latest.links.is_empty() {
        format!("{} links", gpu.latest.links.len())
    } else {
        "\u{2013}".to_owned()
    };

    let mut out = vec![
        temp_line,
        CellLine::new(vec![
            CellSpan::new(" ECC    ", text_style),
            exact_span(&ecc_txt, val_w, ecc_st),
        ]),
        CellLine::new(vec![
            CellSpan::new(" rows   ", text_style),
            exact_span(&rows_txt, val_w, rows_st),
        ]),
        CellLine::new(vec![
            CellSpan::new(" XID    ", text_style),
            exact_span(&xid_txt, val_w, xid_st),
        ]),
        CellLine::new(vec![
            CellSpan::new(" PCIe   ", text_style),
            exact_span(&pcie_txt, val_w, pcie_st),
        ]),
        CellLine::new(vec![
            CellSpan::new(" NVLink ", text_style),
            exact_span(&nvlink_txt, val_w, dim_style),
        ]),
    ];

    if let Some(err) = gpu.worst_link_error()
        && let Some((rate, unit)) = err.dominant_error()
    {
        out.push(CellLine::new(vec![
            CellSpan::blank(8),
            exact_span(&format!("L{} {rate} {unit}", err.link), val_w, bad_bold),
        ]));
    }

    out
}

fn build_summary_lines(
    gpu: &GpuState,
    show_nvlink: bool,
    show_media: bool,
    width: usize,
    pal: &Palette,
) -> [CellLine; 3] {
    let text_style = Style::new().fg(pal.text);
    let warn_style = Style::new().fg(pal.warn);
    let bad_style = Style::new().fg(pal.bad);

    let clk_str = match (
        gpu.latest.clocks.sm_mhz.value(),
        gpu.latest.clocks.sm_max_mhz.value(),
    ) {
        (Some(c), Some(m)) => format!("{c}/{m} MHz"),
        (Some(c), None) => format!("{c} MHz"),
        _ => "\u{2013}".to_owned(),
    };
    let pwr_str = match (gpu.latest.power_w.value(), gpu.latest.power_limit_w.value()) {
        (Some(p), Some(l)) => format!("{p:.0}/{l:.0} W"),
        (Some(p), None) => format!("{p:.0} W"),
        _ => "\u{2013}".to_owned(),
    };
    let throttled = is_power_throttled(gpu) || gpu.throttle_last_min.power_cap_fraction > 0.01;
    let cut_note = if throttled {
        let pct = round_pct_f32(gpu.throttle_last_min.power_cap_fraction).max(1);
        format!(" \u{b7} cut by power cap {pct}% of last min")
    } else {
        String::new()
    };
    let line1 = CellLine::new(vec![exact_span(
        &format!(" clocks {clk_str} \u{b7} power {pwr_str}{cut_note}"),
        width,
        if throttled { warn_style } else { text_style },
    )]);

    let pipes_parts: Vec<String> = select_pipe_entries(gpu, show_media)
        .into_iter()
        .map(|(name, r, _)| {
            let v = r
                .value()
                .map_or_else(|| "\u{2013}".to_owned(), |x| round_pct_f32(x).to_string());
            format!("{name} {v}")
        })
        .collect();
    let line2 = CellLine::new(vec![exact_span(
        &format!(" pipes  {}", pipes_parts.join(" \u{b7} ")),
        width,
        text_style,
    )]);

    let temp_s = gpu
        .latest
        .gpu_temp_c
        .value()
        .map_or_else(|| "\u{2013}".to_owned(), |t| format!("{t:.0}\u{b0}"));
    let dbe = gpu.latest.health.ecc_dbe_total.value().unwrap_or(0);
    let xid_s = gpu
        .session_xid
        .map_or_else(|| "none".to_owned(), |c| c.to_string());
    let nv_s = if !show_nvlink {
        "none".to_owned()
    } else if let Some(a) = gpu.capacity.resolved.nvlink_active_links {
        format!("{a}/{a}")
    } else {
        "\u{2013}".to_owned()
    };
    let (err_s, health_st) = if dbe > 0 || gpu.session_xid.is_some() {
        (String::new(), bad_style)
    } else if let Some(err) = gpu.worst_link_error()
        && let Some((rate, unit)) = err.dominant_error()
    {
        (format!(" \u{b7} L{} {rate} {unit}", err.link), warn_style)
    } else {
        (String::new(), text_style)
    };
    let line3 = CellLine::new(vec![exact_span(
        &format!(
            " health {temp_s} \u{b7} ECC {dbe} \u{b7} XID {xid_s} \u{b7} NVLink {nv_s}{err_s}"
        ),
        width,
        health_st,
    )]);

    [line1, line2, line3]
}

fn format_rank_job_label(
    job: &crate::model::Job,
    rank_idx: usize,
    rank: &crate::model::JobRank,
) -> String {
    if job.ranks.len() <= 1 {
        return job.name.clone();
    }
    if let Some(title) = rank
        .proc_info
        .as_ref()
        .and_then(|p| p.cmdline.as_deref())
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && !s.contains(char::is_whitespace)
                && !s.contains('/')
                && *s != job.name
                && !s.starts_with("python")
        })
    {
        return format!("{} ({title})", job.name);
    }
    let rk = rank
        .local_rank
        .unwrap_or_else(|| u32::try_from(rank_idx).unwrap_or(0));
    format!("{} (rank {rk})", job.name)
}

#[expect(clippy::cast_precision_loss)]
fn format_single_job_occupant(job: &crate::model::Job, gpu_index: u32) -> String {
    let base = if let Some((rank_idx, rank)) = job
        .ranks
        .iter()
        .enumerate()
        .find(|(_, r)| r.gpus.contains(&gpu_index))
    {
        let user = rank
            .proc_info
            .as_ref()
            .and_then(|p| p.user.as_deref())
            .or(job.user.as_deref())
            .unwrap_or("?");
        let memory = rank
            .usages
            .iter()
            .filter(|u| u.gpu_index == gpu_index)
            .filter_map(|u| u.used_bytes)
            .reduce(u64::saturating_add)
            .map_or_else(
                || "memory unknown".to_owned(),
                |bytes| format!("{:.1} GB", bytes as f64 / GIB_F64),
            );
        let label = format_rank_job_label(job, rank_idx, rank);
        format!(
            "pid {} \u{b7} {user} \u{b7} {label} \u{b7} {memory}",
            rank.pid
        )
    } else {
        job.label.clone()
    };

    if let Some(own) = job.stragglers.iter().find(|s| s.gpu_index == gpu_index) {
        format!(
            "{base} \u{b7} \u{25c6} straggler ({})",
            own.summary_clause()
        )
    } else {
        base
    }
}

fn describe_gpu_occupant(model: &Model, gpu: &GpuState) -> (String, bool) {
    let Some(snap) = model.latest_snapshot() else {
        return ("idle".to_owned(), true);
    };
    if matches!(snap.processes, ProcessList::Unavailable) {
        return ("process info unavailable (NVML)".to_owned(), true);
    }
    if !gpu.latest.nvml_visible {
        let mut message = "process list incomplete".to_owned();
        if let Some(job) = model.job_for_gpu(gpu.index) {
            message.push_str(" \u{b7} ");
            message.push_str(&format_single_job_occupant(job, gpu.index));
        }
        return (message, true);
    }

    let matching_jobs: Vec<_> = model
        .jobs()
        .iter()
        .filter(|j| j.gpus.contains(&gpu.index))
        .collect();

    if matching_jobs.is_empty() {
        return ("idle".to_owned(), true);
    }

    if !gpu.migs.is_empty() && matching_jobs.len() > 1 {
        let count = matching_jobs.len();
        let first_name = &matching_jobs[0].name;
        return (
            format!("{count} processes on MIG slices ({first_name}, \u{2026})"),
            false,
        );
    }

    let primary = format_single_job_occupant(matching_jobs[0], gpu.index);
    if matching_jobs.len() > 1 {
        let extras: Vec<String> = matching_jobs[1..]
            .iter()
            .take(2)
            .map(|j| format_single_job_occupant(j, gpu.index))
            .collect();
        return (format!("{primary} + {}", extras.join(" + ")), false);
    }

    (primary, false)
}

fn render_occupant_footer(ctx: &RenderCtx<'_>, gpu: &GpuState, width: usize) -> CellLine {
    let pal = ctx.palette;
    let dim_style = Style::new().fg(pal.dim);
    let text_style = Style::new().fg(pal.text);
    let warn_style = Style::new().fg(pal.warn);
    let (who, is_dim) = describe_gpu_occupant(ctx.model, gpu);
    let has_own_straggler = ctx
        .model
        .job_for_gpu(gpu.index)
        .is_some_and(|j| j.stragglers.iter().any(|s| s.gpu_index == gpu.index));
    let who_style = if is_dim {
        dim_style
    } else if has_own_straggler {
        warn_style
    } else {
        text_style
    };
    if width > 14 {
        CellLine::new(vec![
            CellSpan::new(" on this gpu  ", dim_style),
            exact_span(&who, width - 14, who_style),
        ])
    } else {
        CellLine::new(vec![exact_span(&who, width, who_style)])
    }
}

/// Renders a `GPU` detail pane of `pane_height` rows and `width` columns.
pub(crate) fn render_detail(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    pane_height: usize,
) -> Vec<CellLine> {
    if pane_height == 0 {
        return Vec::new();
    }
    let Some((_, gpu)) = ctx.selected_gpu_state() else {
        return vec![CellLine::blank(width); pane_height];
    };
    let pal = ctx.palette;
    let show_nvlink = ctx.model.has_nvlink();
    let series_count = if show_nvlink { 5 } else { 4 };
    let det = allocate_detail(width, pane_height, series_count);

    let mut out = Vec::with_capacity(pane_height);
    if det.graphs_box > 0 {
        out.extend(render_graphs_box(
            ctx,
            gpu,
            width,
            det.graphs_box,
            det.bordered,
            &det.series_heights,
            show_nvlink,
        ));
    }

    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    match det.info_mode {
        DetailInfoMode::ThreePanels => {
            let w1 = width / 3;
            let w2 = width / 3;
            let w3 = width - w1 - w2;
            let clocks = build_clocks_panel_lines(ctx, gpu, w1.saturating_sub(2));
            let pipes = build_pipes_panel_lines(ctx, gpu, w2.saturating_sub(2));
            let health =
                build_health_panel_lines(ctx.model, gpu, show_nvlink, w3.saturating_sub(2), &pal);
            let b1 = ctx.panel_box(
                &[TitleSegment::keep("clocks & limits", title_bold)],
                &clocks,
                w1,
                9,
                PanelOpts::from_palette(&pal, true),
            );
            let b2 = ctx.panel_box(
                &[TitleSegment::keep("pipes", title_bold)],
                &pipes,
                w2,
                9,
                PanelOpts::from_palette(&pal, true),
            );
            let b3 = ctx.panel_box(
                &[TitleSegment::keep("health", title_bold)],
                &health,
                w3,
                9,
                PanelOpts::from_palette(&pal, true),
            );
            out.extend(ctx.hjoin(&[(w1, b1), (w2, b2), (w3, b3)]));
        }
        DetailInfoMode::TwoPanels => {
            let w1 = width / 2;
            let w2 = width - w1;
            let clocks = build_clocks_panel_lines(ctx, gpu, w1.saturating_sub(2));
            let health =
                build_health_panel_lines(ctx.model, gpu, show_nvlink, w2.saturating_sub(2), &pal);
            let b1 = ctx.panel_box(
                &[TitleSegment::keep("clocks & limits", title_bold)],
                &clocks,
                w1,
                9,
                PanelOpts::from_palette(&pal, true),
            );
            let b2 = ctx.panel_box(
                &[TitleSegment::keep("health", title_bold)],
                &health,
                w2,
                9,
                PanelOpts::from_palette(&pal, true),
            );
            out.extend(ctx.hjoin(&[(w1, b1), (w2, b2)]));
        }
        DetailInfoMode::SummaryLines => {
            out.extend(build_summary_lines(
                gpu,
                show_nvlink,
                ctx.state.show_media,
                width,
                &pal,
            ));
        }
        DetailInfoMode::None => {}
    }

    let target_before_bottom = pane_height.saturating_sub(det.bottom_line);
    while out.len() < target_before_bottom {
        out.push(CellLine::default());
    }

    if det.bottom_line > 0 {
        out.push(render_occupant_footer(ctx, gpu, width));
    }

    out
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::snapshot::{GpuProcess, GpuSample, HostSample, ProcInfo, ProcessList, Snapshot};

    #[test]
    fn incomplete_queries_preserve_the_known_occupant() {
        let mut model = Model::new();
        model.ingest(Snapshot {
            gpus: vec![GpuSample {
                uuid: "GPU-0".into(),
                ..GpuSample::default()
            }],
            processes: ProcessList::Listed(vec![GpuProcess {
                pid: 456,
                gpu_uuid: "GPU-0".into(),
                ..GpuProcess::default()
            }]),
            ..Snapshot::default()
        });
        let (text, _) = describe_gpu_occupant(&model, model.gpu(0).unwrap());
        assert!(
            text.contains("incomplete") && text.contains("pid 456"),
            "{text}"
        );
        assert!(!text.contains("0.0 GB"));
    }

    #[test]
    fn occupant_footer_includes_worker_title_or_rank_under_slurmstepd() {
        let gpus = vec![
            GpuSample {
                index: 0,
                uuid: "GPU-0".to_owned(),
                nvml_visible: true,
                ..GpuSample::default()
            },
            GpuSample {
                index: 1,
                uuid: "GPU-1".to_owned(),
                nvml_visible: true,
                ..GpuSample::default()
            },
        ];
        let snap = Snapshot {
            gpus,
            processes: ProcessList::Listed(vec![
                GpuProcess {
                    pid: 201,
                    gpu_uuid: "GPU-0".to_owned(),
                    gpu_instance: None,
                    used_bytes: Some(74 << 30),
                    share: Some(0.8),
                    ..GpuProcess::default()
                },
                GpuProcess {
                    pid: 202,
                    gpu_uuid: "GPU-1".to_owned(),
                    gpu_instance: None,
                    used_bytes: Some(74 << 30),
                    share: Some(0.8),
                    ..GpuProcess::default()
                },
            ]),
            host: HostSample {
                procs: vec![
                    ProcInfo {
                        pid: 100,
                        ppid: 1,
                        user: Some("root".to_owned()),
                        comm: "slurmstepd".to_owned(),
                        cmdline: Some("slurmstepd: [1000.0]".to_owned()),
                        ..ProcInfo::default()
                    },
                    ProcInfo {
                        pid: 200,
                        ppid: 100,
                        user: Some("alice".to_owned()),
                        comm: "python".to_owned(),
                        cmdline: Some(
                            "python -m sglang.launch_server --model-path /models/deepseek-r1"
                                .to_owned(),
                        ),
                        ..ProcInfo::default()
                    },
                    ProcInfo {
                        pid: 201,
                        ppid: 200,
                        user: Some("alice".to_owned()),
                        comm: "sglang::schedul".to_owned(),
                        cmdline: Some("sglang::scheduler_TP0".to_owned()),
                        ..ProcInfo::default()
                    },
                    ProcInfo {
                        pid: 202,
                        ppid: 200,
                        user: Some("alice".to_owned()),
                        comm: "python".to_owned(),
                        cmdline: Some("python -m sglang.launch_server".to_owned()),
                        local_rank: Some(1),
                        ..ProcInfo::default()
                    },
                ],
                ..HostSample::default()
            },
            ..Snapshot::default()
        };

        let mut model = Model::new();
        model.ingest(snap);

        let Some(g0) = model.gpu(0) else {
            panic!("GPU 0 missing");
        };
        let (who0, dim0) = describe_gpu_occupant(&model, g0);
        assert!(!dim0);
        assert_eq!(
            who0,
            "pid 201 \u{b7} alice \u{b7} sglang deepseek-r1 (sglang::scheduler_TP0) \u{b7} 74.0 GB"
        );

        let Some(g1) = model.gpu(1) else {
            panic!("GPU 1 missing");
        };
        let (who1, _) = describe_gpu_occupant(&model, g1);
        assert_eq!(
            who1,
            "pid 202 \u{b7} alice \u{b7} sglang deepseek-r1 (rank 1) \u{b7} 74.0 GB"
        );
    }

    fn build_cotenant_and_degraded_model() -> Model {
        use crate::snapshot::{Clocks, DcgmStatus, Health, Profiling, Reading};

        let gpus: Vec<GpuSample> = (0..4_u32)
            .map(|i| GpuSample {
                index: i,
                uuid: format!("GPU-{i}"),
                nvml_visible: true,
                prof: Profiling {
                    sm_active: Reading::Value(match i {
                        1 => 0.54,
                        2 => 0.0,
                        _ => 0.86,
                    }),
                    tensor: Reading::Value(if i == 2 { 0.0 } else { 0.70 }),
                    ..Profiling::default()
                },
                clocks: Clocks {
                    sm_mhz: Reading::Value(1980),
                    sm_max_mhz: Reading::Value(1980),
                    ..Clocks::default()
                },
                health: Health {
                    pcie_gen: Reading::Value(if i == 1 { 3 } else { 5 }),
                    pcie_width: Reading::Value(16),
                    pcie_replays: Reading::Value(0),
                    ..Health::default()
                },
                ..GpuSample::default()
            })
            .collect();
        let mut procs = vec![
            ProcInfo {
                pid: 40,
                ppid: 1,
                user: Some("alice".into()),
                comm: "torchrun".into(),
                cmdline: Some("torchrun train.py".into()),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 90,
                ppid: 1,
                user: Some("bob".into()),
                comm: "python".into(),
                cmdline: Some("python cotenant.py".into()),
                ..ProcInfo::default()
            },
        ];
        let mut gprocs = vec![GpuProcess {
            pid: 90,
            gpu_uuid: "GPU-0".into(),
            gpu_instance: None,
            used_bytes: Some(12 << 30),
            share: Some(0.4),
            ..GpuProcess::default()
        }];
        for i in 0..4_u32 {
            procs.push(ProcInfo {
                pid: 41 + i,
                ppid: 40,
                user: Some("alice".into()),
                comm: "python".into(),
                local_rank: Some(i),
                ..ProcInfo::default()
            });
            gprocs.push(GpuProcess {
                pid: 41 + i,
                gpu_uuid: format!("GPU-{i}"),
                gpu_instance: None,
                used_bytes: Some(30 << 30),
                share: Some(0.5),
                ..Default::default()
            });
        }
        let mut model = Model::new();
        model.ingest(Snapshot {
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
    fn detail_surfaces_downgraded_pcie_mps_cotenants_and_straggler_footer() {
        use crate::views::ViewState;

        let model = build_cotenant_and_degraded_model();
        let (who0, _) = describe_gpu_occupant(&model, model.gpu(0).unwrap());
        assert!(who0.contains("bob") && who0.contains("90"), "{who0}");

        let st1 = ViewState {
            selected_gpu: 1,
            ..ViewState::default()
        };
        let mut ctx1 = RenderCtx::new(&model, &st1);
        let d1 = render_detail(&mut ctx1, 120, 32)
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !d1.contains("Gen3 x16 \u{2713}") && d1.contains("degraded"),
            "{d1}"
        );

        let st2 = ViewState {
            selected_gpu: 2,
            ..ViewState::default()
        };
        let mut ctx2 = RenderCtx::new(&model, &st2);
        let d2 = render_detail(&mut ctx2, 120, 32)
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            d2.contains("straggler") && d2.contains("rank stalled"),
            "{d2}"
        );
    }

    #[test]
    fn detail_surfaces_nvenc_and_nvdec_only_when_media_enabled() {
        use crate::snapshot::{GpuSample, Profiling, Reading, Snapshot};
        use crate::views::ViewState;

        let mut model = Model::new();
        model.ingest(Snapshot {
            gpus: vec![GpuSample {
                index: 0,
                uuid: "GPU-0".to_owned(),
                name: "NVIDIA L40S".to_owned(),
                prof: Profiling {
                    sm_active: Reading::Value(0.55),
                    tensor: Reading::Value(0.30),
                    tensor_hmma: Reading::Value(0.25),
                    tensor_imma: Reading::Value(0.05),
                    dram: Reading::Value(0.40),
                    fp32: Reading::Value(0.20),
                    fp16: Reading::Value(0.15),
                    int: Reading::Value(0.10),
                    ..Profiling::default()
                },
                enc_util: Reading::Value(0.44),
                dec_util: Reading::Value(0.77),
                ..GpuSample::default()
            }],
            ..Snapshot::default()
        });

        let hidden = ViewState::default();
        let mut ctx_hidden = RenderCtx::new(&model, &hidden);
        let txt_hidden = render_detail(&mut ctx_hidden, 120, 32)
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!txt_hidden.contains("NVENC") && !txt_hidden.contains("NVDEC"));

        let shown = ViewState {
            show_media: true,
            ..ViewState::default()
        };
        let mut ctx_wide = RenderCtx::new(&model, &shown);
        let txt_wide = render_detail(&mut ctx_wide, 120, 32)
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            txt_wide.contains("NVENC")
                && txt_wide.contains("44%")
                && txt_wide.contains("NVDEC")
                && txt_wide.contains("77%"),
            "{txt_wide}"
        );

        // Compact SummaryLines mode also surfaces NVENC/NVDEC when show_media is enabled.
        let mut ctx_compact = RenderCtx::new(&model, &shown);
        let txt_compact = render_detail(&mut ctx_compact, 100, 14)
            .iter()
            .map(CellLine::plain_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            txt_compact.contains("NVENC 44") && txt_compact.contains("NVDEC 77"),
            "{txt_compact}"
        );
    }
}
