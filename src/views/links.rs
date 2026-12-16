// src/views/links.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Interconnect links screen: per-`GPU` `NVLink`/`PCIe`/`NIC` table, per-link vertical
//! throughput & error bars, `NUMA`/`PCIe` switch topology, and capacity-scaled traffic history.

use std::collections::BTreeMap;

use ratatui::style::{Modifier, Style};

use crate::layout::{
    FittedColumn, LinksCol, allocate_links, fit_columns, inner_height, inner_width, links_columns,
    window_start,
};
use crate::model::GpuState;
use crate::snapshot::{DcgmStatus, LinkSample, NicSample, Reading, Snapshot, TopoEntry};
use crate::ui::{
    CellLine, CellSpan, GraphSeries, HitTarget, MetricHue, Palette, PanelOpts, ScrollThumb,
    TitleSegment, Tone, bar_color, exact_span, graph_stack, pad_right, vertical_bar_column,
};
use crate::views::RenderCtx;
use crate::views::format::{compact_bdf, dash_cell, nvlink_cell, ring_tail_f32, up_down_gbs_cell};

fn find_gpu_topo<'a>(snap: &'a Snapshot, pci_bus_id: &str) -> Option<&'a TopoEntry> {
    if pci_bus_id.is_empty() {
        return None;
    }
    let norm = compact_bdf(pci_bus_id);
    snap.host
        .topology
        .gpus
        .iter()
        .find(|e| e.id == pci_bus_id || compact_bdf(&e.id) == norm)
}

fn find_nic_topo<'a>(snap: &'a Snapshot, nic_name: &str) -> Option<&'a TopoEntry> {
    snap.host.topology.nics.iter().find(|e| e.id == nic_name)
}

fn paired_nic_for_gpu<'a>(
    snap: &'a Snapshot,
    gpus: &[GpuState],
    gpu_pos: usize,
) -> Option<&'a NicSample> {
    if snap.host.nics.is_empty() {
        return None;
    }
    let gpu = gpus.get(gpu_pos)?;
    if let Some(gt) = find_gpu_topo(snap, &gpu.latest.pci_bus_id) {
        if let Some(sw) = gt.switch.as_deref() {
            let nics_on_sw: Vec<&NicSample> = snap
                .host
                .nics
                .iter()
                .filter(|n| {
                    find_nic_topo(snap, &n.name).and_then(|nt| nt.switch.as_deref()) == Some(sw)
                })
                .collect();
            if !nics_on_sw.is_empty() {
                let rank_on_sw = gpus[..gpu_pos]
                    .iter()
                    .filter(|peer| {
                        find_gpu_topo(snap, &peer.latest.pci_bus_id)
                            .and_then(|pt| pt.switch.as_deref())
                            == Some(sw)
                    })
                    .count();
                return Some(nics_on_sw[rank_on_sw % nics_on_sw.len()]);
            }
        }

        if snap.host.nics.len() == gpus.len() {
            return snap.host.nics.get(gpu_pos);
        }

        if let Some(nm) = gt.numa_node {
            let nics_on_nm: Vec<&NicSample> = snap
                .host
                .nics
                .iter()
                .filter(|n| find_nic_topo(snap, &n.name).and_then(|nt| nt.numa_node) == Some(nm))
                .collect();
            if !nics_on_nm.is_empty() {
                let rank_on_nm = gpus[..gpu_pos]
                    .iter()
                    .filter(|peer| {
                        find_gpu_topo(snap, &peer.latest.pci_bus_id).and_then(|pt| pt.numa_node)
                            == Some(nm)
                    })
                    .count();
                return Some(nics_on_nm[rank_on_nm % nics_on_nm.len()]);
            }
        }
    }

    if snap.host.nics.len() == gpus.len() {
        return snap.host.nics.get(gpu_pos);
    }
    if snap.host.nics.len() == 1 {
        return snap.host.nics.first();
    }
    None
}

fn render_links_errors_cell(
    gpu: &GpuState,
    reconnecting: bool,
    width: usize,
    pal: &Palette,
) -> Vec<CellSpan> {
    let dim_style = Style::new().fg(pal.dim);
    let warn_style = Style::new().fg(pal.warn);

    if reconnecting {
        return dash_cell(width, dim_style);
    }
    if let Some(err) = gpu.worst_link_error()
        && let Some((rate, unit)) = err.dominant_error()
    {
        if width >= 20 {
            let lead = format!("L{} {rate}", err.link);
            let suf = format!(" {unit}");
            if lead.len() + suf.len() < width {
                let trail = width - lead.len() - suf.len();
                return vec![
                    CellSpan::new(lead, warn_style),
                    CellSpan::new(format!("{suf}{}", " ".repeat(trail)), dim_style),
                ];
            }
            return vec![exact_span(
                &format!("L{} {rate} {unit}", err.link),
                width,
                warn_style,
            )];
        }
        return vec![exact_span(&format!("!{rate}"), width, warn_style)];
    }
    vec![CellSpan::new(pad_right("0", width), dim_style)]
}

fn render_links_row(
    ctx: &RenderCtx<'_>,
    gpu: &GpuState,
    paired_nic: Option<&NicSample>,
    reconnecting: bool,
    cols: &[FittedColumn<LinksCol>],
) -> CellLine {
    let pal = ctx.palette;
    let on = gpu.index == ctx.selected_gpu;
    let dim_style = Style::new().fg(pal.dim);
    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);
    let idx_style = if on {
        Style::new().fg(pal.bright).add_modifier(Modifier::BOLD)
    } else {
        Style::new().fg(pal.text)
    };

    let nv_cap = gpu.capacity.nvlink_capacity_bytes_per_s;
    let mut spans = Vec::with_capacity(cols.len() * 3);

    for col in cols {
        let w = col.width;
        match col.id {
            LinksCol::Gpu => {
                let idx_str = format!("{:>2}", gpu.index);
                if 2 + idx_str.len() <= w {
                    spans.push(CellSpan::plain(" "));
                    spans.push(CellSpan::new(
                        if on { "\u{25b8}" } else { " " },
                        accent_bold,
                    ));
                    spans.push(CellSpan::new(idx_str.clone(), idx_style));
                    let rem = w - 2 - idx_str.len();
                    if rem > 0 {
                        spans.push(CellSpan::blank(rem));
                    }
                } else {
                    spans.push(exact_span(&idx_str, w, idx_style));
                }
            }
            LinksCol::Tx => {
                let reading = if reconnecting {
                    Reading::Blank
                } else {
                    gpu.latest.nvlink_tx_bytes_per_s
                };
                spans.extend(nvlink_cell(
                    reading,
                    nv_cap,
                    w,
                    ctx.state.scheme,
                    ctx.state.depth,
                    &pal,
                ));
            }
            LinksCol::Rx => {
                let reading = if reconnecting {
                    Reading::Blank
                } else {
                    gpu.latest.nvlink_rx_bytes_per_s
                };
                spans.extend(nvlink_cell(
                    reading,
                    nv_cap,
                    w,
                    ctx.state.scheme,
                    ctx.state.depth,
                    &pal,
                ));
            }
            LinksCol::Pcie => {
                let tx = (!reconnecting)
                    .then(|| gpu.latest.pcie_tx_bytes_per_s.value())
                    .flatten();
                let rx = (!reconnecting)
                    .then(|| gpu.latest.pcie_rx_bytes_per_s.value())
                    .flatten();
                spans.extend(up_down_gbs_cell(tx, rx, w, &pal));
            }
            LinksCol::Nic => {
                if let Some(nic) = paired_nic
                    && w >= 12
                {
                    let name_w = 7.min(w - 5);
                    spans.push(exact_span(&nic.name, name_w, dim_style));
                    spans.push(CellSpan::blank(1));
                    spans.extend(up_down_gbs_cell(
                        Some(nic.tx_bytes_per_s),
                        Some(nic.rx_bytes_per_s),
                        w - name_w - 1,
                        &pal,
                    ));
                } else {
                    spans.extend(dash_cell(w, dim_style));
                }
            }
            LinksCol::Errors => spans.extend(render_links_errors_cell(gpu, reconnecting, w, &pal)),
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

fn render_links_table_box(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    box_height: usize,
    bordered: bool,
    has_nvlink: bool,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let iw = inner_width(width, bordered);
    let ih = inner_height(box_height, bordered);
    let vis = ih.saturating_sub(1);
    let gpus = ctx.model.gpus();
    let gpu_count = gpus.len();

    let sel_pos = ctx.selected_gpu_state().map_or(0, |(pos, _)| pos);
    let st = window_start(gpu_count.max(1), vis, sel_pos);
    let cols = fit_columns(links_columns(has_nvlink), iw);
    let dim_style = Style::new().fg(pal.dim);
    let snap = ctx.model.latest_snapshot();
    let reconnecting = snap.is_some_and(|s| s.dcgm == DcgmStatus::Reconnecting);

    let mut lines = Vec::with_capacity(ih);
    if ih > 0 {
        let hdr_spans: Vec<CellSpan> = cols
            .iter()
            .map(|c| CellSpan::new(pad_right(c.id.header(c.width), c.width), dim_style))
            .collect();
        lines.push(CellLine::new(hdr_spans));

        if gpus.is_empty() {
            if vis > 0 {
                lines.push(CellLine::new(vec![exact_span(
                    " No GPUs reported.",
                    iw,
                    dim_style,
                )]));
            }
        } else {
            for (offset, gpu) in gpus.iter().enumerate().skip(st).take(vis) {
                let paired = snap.and_then(|s| paired_nic_for_gpu(s, gpus, offset));
                lines.push(render_links_row(ctx, gpu, paired, reconnecting, &cols));
            }
        }
    }

    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);
    let main_title = if has_nvlink {
        "nvlink \u{b7} pcie \u{b7} nic"
    } else {
        "pcie \u{b7} nic"
    };
    let mut title = vec![TitleSegment::keep(main_title, title_bold)];
    if gpu_count > vis && vis > 0 {
        let end = (st + vis).min(gpu_count);
        title.push(TitleSegment::keep(
            format!(" {}-{end} of {gpu_count}", st + 1),
            accent_bold,
        ));
    }
    if has_nvlink && let Some((_, sel_gpu)) = ctx.selected_gpu_state() {
        if let Some(active) = sel_gpu.capacity.resolved.nvlink_active_links {
            title.push(TitleSegment::droppable(
                format!(" \u{b7} {active} links per GPU"),
                dim_style,
                3,
            ));
        }
        if let Some(cap) = sel_gpu.capacity.nvlink_capacity_bytes_per_s {
            title.push(TitleSegment::droppable(
                format!(" \u{b7} {:.0} GB/s each way", cap / 1.0e9),
                dim_style,
                2,
            ));
        }
    }

    let opts =
        PanelOpts::from_palette(&pal, bordered).with_scroll(ScrollThumb::new(st, vis, gpu_count));
    ctx.panel_box(&title, &lines, width, box_height, opts)
}

fn append_link_footer_rows(
    link_samples: &[LinkSample],
    err_flags: &[bool],
    (shown, cell_w, lab): (usize, usize, usize),
    (has_lbl_row, has_err_row): (bool, bool),
    pal: &Palette,
    out_rows: &mut Vec<CellLine>,
) {
    let dim_style = Style::new().fg(pal.dim);
    let bad_bold = Style::new().fg(pal.bad).add_modifier(Modifier::BOLD);
    let grid_w = shown * cell_w;

    if has_lbl_row {
        let mut buf = vec![b' '; grid_w];
        let step = if cell_w >= 3 { 1 } else { 3 };
        for (i, sample) in link_samples.iter().take(shown).enumerate() {
            if i % step == 0 {
                let s = sample.link.to_string();
                let bytes = s.as_bytes();
                let pos = i * cell_w;
                if pos + bytes.len() <= buf.len() {
                    buf[pos..pos + bytes.len()].copy_from_slice(bytes);
                }
            }
        }
        let lbl_txt = String::from_utf8(buf).unwrap_or_default();
        let mut spans = Vec::with_capacity(2);
        if lab > 0 {
            spans.push(exact_span("   link", lab, dim_style));
        }
        spans.push(CellSpan::new(lbl_txt, dim_style));
        out_rows.push(CellLine::new(spans));
    }

    if has_err_row {
        let mut buf = vec![b' '; grid_w];
        for (i, &is_err) in err_flags.iter().enumerate() {
            let pos = i * cell_w;
            if is_err && pos < buf.len() {
                buf[pos] = b'!';
            }
        }
        let err_txt = String::from_utf8(buf).unwrap_or_default();
        let mut spans = Vec::with_capacity(2);
        if lab > 0 {
            spans.push(CellSpan::blank(lab));
        }
        spans.push(CellSpan::new(err_txt, bad_bold));
        out_rows.push(CellLine::new(spans));
    }
}

fn compute_link_columns(
    ctx: &RenderCtx<'_>,
    gpu: &GpuState,
    link_samples: &[LinkSample],
    shown: usize,
    vh: usize,
    per_link_cap: f64,
    reconnecting: bool,
) -> (Vec<(Vec<char>, Style)>, Vec<bool>) {
    let pal = ctx.palette;
    let mut cols_chars: Vec<(Vec<char>, Style)> = Vec::with_capacity(shown);
    let mut err_flags: Vec<bool> = Vec::with_capacity(shown);

    for sample in link_samples.iter().take(shown) {
        let has_err = gpu
            .link_rates
            .iter()
            .any(|r| r.link == sample.link && r.has_errors());
        err_flags.push(has_err);

        let bps = if reconnecting {
            0.0
        } else {
            sample
                .tx_bytes_per_s
                .value()
                .unwrap_or(0.0)
                .max(sample.rx_bytes_per_s.value().unwrap_or(0.0))
                .max(0.0)
        };
        #[expect(clippy::cast_possible_truncation)]
        let frac = ((bps / per_link_cap).clamp(0.0, 1.0)) as f32;
        let fg = if has_err {
            pal.bad
        } else {
            bar_color(
                ctx.state.scheme,
                ctx.state.depth,
                MetricHue::Nvlink,
                frac,
                Tone::Text,
            )
        };
        cols_chars.push((
            vertical_bar_column(frac, vh),
            Style::new().fg(fg).bg(pal.track),
        ));
    }
    (cols_chars, err_flags)
}

fn append_link_bar_rows(
    cols_chars: &[(Vec<char>, Style)],
    (vh, lab, bar_w, cell_w): (usize, usize, usize, usize),
    top_axis: &str,
    dim_style: Style,
    out_rows: &mut Vec<CellLine>,
) {
    for r in 0..vh {
        let mut spans = Vec::with_capacity(1 + cols_chars.len() * 2);
        if lab > 0 {
            let axis_txt = if r == 0 {
                top_axis
            } else if r + 1 == vh && vh > 1 {
                "   0"
            } else {
                ""
            };
            spans.push(exact_span(axis_txt, lab, dim_style));
        }
        for (col_ch, col_style) in cols_chars {
            let ch = col_ch.get(r).copied().unwrap_or(' ');
            spans.push(CellSpan::new(
                std::iter::repeat_n(ch, bar_w).collect::<String>(),
                *col_style,
            ));
            if cell_w > bar_w {
                spans.push(CellSpan::blank(cell_w - bar_w));
            }
        }
        out_rows.push(CellLine::new(spans));
    }
}

fn render_per_link_bars_box(
    ctx: &mut RenderCtx<'_>,
    gpu: &GpuState,
    width: usize,
    box_height: usize,
    bordered: bool,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let iw = inner_width(width, bordered);
    let ih = inner_height(box_height, bordered);
    let dim_style = Style::new().fg(pal.dim);
    let reconnecting = ctx
        .model
        .latest_snapshot()
        .is_some_and(|s| s.dcgm == DcgmStatus::Reconnecting);

    let link_samples = gpu.latest.links.as_slice();
    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    let title = TitleSegment::keep(format!("links of gpu {}", gpu.index), title_bold);
    if link_samples.is_empty() {
        let row = CellLine::new(vec![exact_span(
            " Per-link data unavailable",
            iw,
            dim_style,
        )]);
        return ctx.panel_box(
            &[title],
            &[row],
            width,
            box_height,
            PanelOpts::from_palette(&pal, bordered),
        );
    }

    let has_lbl_row = ih >= 2;
    let has_err_row = ih >= 3;
    let vh = ih
        .saturating_sub(usize::from(has_lbl_row) + usize::from(has_err_row))
        .max(1);

    let lab = if iw >= 46 && iw >= link_samples.len() + 10 {
        10
    } else {
        0
    };
    let avail = iw.saturating_sub(lab);
    let shown = link_samples.len().min(avail.max(1));
    let cell_w = avail.checked_div(shown).map_or(1, |w| w.clamp(1, 4));
    let bar_w = if cell_w >= 2 { cell_w - 1 } else { 1 };

    let observed_peak = link_samples
        .iter()
        .filter_map(|l| {
            let m = l
                .tx_bytes_per_s
                .value()
                .unwrap_or(0.0)
                .max(l.rx_bytes_per_s.value().unwrap_or(0.0));
            (m.is_finite() && m > 0.0).then_some(m)
        })
        .fold(0.0_f64, f64::max);
    let per_link_cap = gpu
        .capacity
        .nvlink_per_link_bytes_per_s
        .filter(|&c| c > 0.0)
        .unwrap_or_else(|| observed_peak.max(25.0e9));

    let (cols_chars, err_flags) = compute_link_columns(
        ctx,
        gpu,
        link_samples,
        shown,
        vh,
        per_link_cap,
        reconnecting,
    );

    let top_axis = format!(" {:>3.0} GB/s", per_link_cap / 1.0e9);
    let mut out_rows = Vec::with_capacity(ih);
    if ih > 0 {
        append_link_bar_rows(
            &cols_chars,
            (vh, lab, bar_w, cell_w),
            &top_axis,
            dim_style,
            &mut out_rows,
        );
        append_link_footer_rows(
            link_samples,
            &err_flags,
            (shown, cell_w, lab),
            (has_lbl_row, has_err_row),
            &pal,
            &mut out_rows,
        );
    }

    let sub = gpu.worst_link_error().map_or_else(
        || format!(" \u{b7} {} links", link_samples.len()),
        |err| format!(" \u{b7} link {} is retrying", err.link),
    );
    let title = [title, TitleSegment::droppable(sub, dim_style, 1)];
    ctx.panel_box(
        &title,
        &out_rows,
        width,
        box_height,
        PanelOpts::from_palette(&pal, bordered),
    )
}

fn compress_nic_names(names: &[&str]) -> String {
    let Some(&first) = names.first() else {
        return String::new();
    };
    if names.len() == 1 {
        return first.to_owned();
    }
    if let Some((prefix, _)) = first.rsplit_once('_') {
        let with_us = format!("{prefix}_");
        let mut suffixes = Vec::with_capacity(names.len());
        let mut all_match = true;
        for &n in names {
            if let Some(suf) = n.strip_prefix(&with_us)
                && !suf.is_empty()
                && suf.bytes().all(|b| b.is_ascii_digit())
            {
                suffixes.push(suf);
            } else {
                all_match = false;
                break;
            }
        }
        if all_match {
            return format!("{with_us}{}", suffixes.join(","));
        }
    }
    names.join(",")
}

fn matching_nics_for_group<'a>(
    snap: &'a Snapshot,
    numa_opt: Option<u32>,
    sw_opt: Option<&str>,
) -> Vec<&'a str> {
    if let Some(sw) = sw_opt {
        snap.host
            .nics
            .iter()
            .filter(|n| {
                find_nic_topo(snap, &n.name).and_then(|nt| nt.switch.as_deref()) == Some(sw)
            })
            .map(|n| n.name.as_str())
            .collect()
    } else if let Some(nm) = numa_opt {
        snap.host
            .nics
            .iter()
            .filter(|n| find_nic_topo(snap, &n.name).and_then(|nt| nt.numa_node) == Some(nm))
            .map(|n| n.name.as_str())
            .collect()
    } else {
        Vec::new()
    }
}

struct NumaSwitchGroup<'a> {
    sw_num: Option<usize>,
    gpus: Vec<u32>,
    nics: Vec<&'a str>,
}

fn format_numa_topology_line(
    numa_opt: Option<u32>,
    groups: &[NumaSwitchGroup<'_>],
    selected_gpu: u32,
    long_form: bool,
    pal: &Palette,
) -> CellLine {
    let dim_style = Style::new().fg(pal.dim);
    let text_style = Style::new().fg(pal.text);
    let accent_bold = Style::new().fg(pal.accent).add_modifier(Modifier::BOLD);

    let mut spans = vec![CellSpan::new(
        numa_opt.map_or_else(|| " NUMA ?  ".to_owned(), |n| format!(" NUMA {n}  ")),
        dim_style,
    )];

    for (group_idx, group) in groups.iter().enumerate() {
        if group_idx > 0 {
            let ends_with_space = spans.last().is_some_and(|s| s.text.ends_with(' '));
            spans.push(CellSpan::new(
                if ends_with_space { "  " } else { "   " },
                dim_style,
            ));
        }

        for (i, &g_idx) in group.gpus.iter().enumerate() {
            let is_sel = g_idx == selected_gpu;
            let trailing = if i + 1 < group.gpus.len()
                || (long_form && group.sw_num.is_some())
                || !group.nics.is_empty()
            {
                " "
            } else {
                ""
            };
            spans.push(
                CellSpan::new(
                    format!("GPU{g_idx}{trailing}"),
                    if is_sel { accent_bold } else { text_style },
                )
                .with_target(HitTarget::GpuRow(g_idx)),
            );
        }

        if let Some(sw_num) = group.sw_num {
            if long_form {
                let sw_txt = if group.nics.is_empty() {
                    format!("\u{2500} PCIe sw {sw_num}")
                } else {
                    format!("\u{2500} PCIe sw {sw_num} \u{2500} ")
                };
                spans.push(CellSpan::new(sw_txt, dim_style));
            } else if !group.nics.is_empty() {
                spans.push(CellSpan::new("\u{2192} ", dim_style));
            }
        } else if !group.nics.is_empty() {
            spans.push(CellSpan::new("\u{2192} ", dim_style));
        }

        if !group.nics.is_empty() {
            let nic_txt = if long_form {
                group.nics.join(" ")
            } else {
                compress_nic_names(&group.nics)
            };
            spans.push(CellSpan::new(nic_txt, text_style));
        }
    }

    CellLine::new(spans)
}

fn build_topology_numa_lines(ctx: &RenderCtx<'_>, iw: usize) -> Vec<CellLine> {
    let pal = ctx.palette;
    let text_style = Style::new().fg(pal.text);
    let try_long_form = iw >= 86;

    let Some(snap) = ctx.model.latest_snapshot() else {
        return Vec::new();
    };

    let mut by_numa: BTreeMap<Option<u32>, Vec<(u32, Option<String>)>> = BTreeMap::new();
    let mut non_numa: Vec<(u32, Option<String>)> = Vec::new();
    for gpu in ctx.model.gpus() {
        let topo = find_gpu_topo(snap, &gpu.latest.pci_bus_id);
        let numa = topo.and_then(|t| t.numa_node);
        let sw = topo.and_then(|t| t.switch.clone());
        if numa.is_some() {
            by_numa.entry(numa).or_default().push((gpu.index, sw));
        } else {
            non_numa.push((gpu.index, sw));
        }
    }
    if !non_numa.is_empty() {
        by_numa.insert(None, non_numa);
    }

    let mut switch_ids: Vec<String> = Vec::new();
    let mut out = Vec::with_capacity(by_numa.len());

    for (numa_opt, entries) in by_numa {
        let mut raw_groups: Vec<(Option<String>, Vec<u32>)> = Vec::new();
        for (g_idx, sw_opt) in entries {
            if let Some(pos) = raw_groups
                .iter()
                .position(|(s, _)| s.is_some() && *s == sw_opt)
            {
                raw_groups[pos].1.push(g_idx);
            } else if sw_opt.is_none()
                && let Some(last) = raw_groups.last_mut()
                && last.0.is_none()
            {
                last.1.push(g_idx);
            } else {
                raw_groups.push((sw_opt, vec![g_idx]));
            }
        }

        let groups: Vec<NumaSwitchGroup<'_>> = raw_groups
            .into_iter()
            .map(|(sw_opt, gpus)| {
                let nics = matching_nics_for_group(snap, numa_opt, sw_opt.as_deref());
                let sw_num = sw_opt.map(|sw| {
                    switch_ids.iter().position(|s| *s == sw).unwrap_or_else(|| {
                        switch_ids.push(sw);
                        switch_ids.len() - 1
                    })
                });
                NumaSwitchGroup { sw_num, gpus, nics }
            })
            .collect();

        let mut line =
            format_numa_topology_line(numa_opt, &groups, ctx.selected_gpu, try_long_form, &pal);
        if try_long_form && line.cell_width() > iw {
            line = format_numa_topology_line(numa_opt, &groups, ctx.selected_gpu, false, &pal);
        }
        if line.cell_width() <= iw {
            out.push(line);
        } else {
            out.push(CellLine::new(vec![exact_span(
                &line.plain_text(),
                iw,
                text_style,
            )]));
        }
    }

    out
}

fn render_topology_box(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    box_height: usize,
    bordered: bool,
    has_nvlink: bool,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let iw = inner_width(width, bordered);
    let ih = inner_height(box_height, bordered);
    let dim_style = Style::new().fg(pal.dim);
    let text_style = Style::new().fg(pal.text);
    let gpu_count = ctx.model.gpus().len();

    let note = if !has_nvlink {
        if gpu_count <= 1 {
            " Single GPU: no NVLink peers."
        } else {
            " PCIe interconnect only: GPUs communicate via PCIe."
        }
    } else if ctx.model.gpus().iter().any(|g| g.latest.links.is_empty()) {
        " Aggregate NVLink rates do not identify individual links or peers."
    } else {
        " Traffic is known per GPU and per link. Peer traffic is unavailable."
    };

    let mut lines = Vec::with_capacity(ih);
    if ih >= 2 {
        let max_topo_lines = ih - 1;
        let numa_lines = build_topology_numa_lines(ctx, iw);
        if numa_lines.len() <= max_topo_lines {
            lines.extend(numa_lines);
        } else if max_topo_lines == 1 {
            let joined = numa_lines
                .iter()
                .map(|l| l.plain_text().trim().to_owned())
                .collect::<Vec<_>>()
                .join("  \u{b7}  ");
            lines.push(CellLine::new(vec![exact_span(
                &format!(" {joined}"),
                iw,
                text_style,
            )]));
        } else {
            lines.extend(numa_lines.iter().take(max_topo_lines - 1).cloned());
            let rest = numa_lines[max_topo_lines - 1..]
                .iter()
                .map(|l| l.plain_text().trim().to_owned())
                .collect::<Vec<_>>()
                .join("  \u{b7}  ");
            lines.push(CellLine::new(vec![exact_span(
                &format!(" {rest}"),
                iw,
                text_style,
            )]));
        }
    }
    if ih >= 1 && lines.len() < ih {
        lines.push(CellLine::new(vec![exact_span(note, iw, dim_style)]));
    }

    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    ctx.panel_box(
        &[TitleSegment::keep("topology", title_bold)],
        &lines,
        width,
        box_height,
        PanelOpts::from_palette(&pal, bordered),
    )
}

fn render_traffic_box(
    ctx: &mut RenderCtx<'_>,
    gpu_pos: usize,
    gpu: &GpuState,
    width: usize,
    box_height: usize,
    bordered: bool,
    has_nvlink: bool,
) -> Vec<CellLine> {
    let pal = ctx.palette;
    let iw = inner_width(width, bordered);
    let ih = inner_height(box_height, bordered);
    let lab = if iw >= 60 { 19 } else { 0 };
    let gw = iw.saturating_sub(lab);
    let samples = gw.saturating_mul(2).max(1);
    let snap = ctx.model.latest_snapshot();
    let reconnecting = snap.is_some_and(|s| s.dcgm == DcgmStatus::Reconnecting);

    let mut backing: Vec<(&'static str, Vec<f32>, MetricHue, String)> = Vec::with_capacity(3);

    if has_nvlink {
        let nv_vals = ring_tail_f32(&gpu.history.nvlink_tx_util, samples);
        let nv_rd = if reconnecting {
            "\u{2013}".to_owned()
        } else {
            gpu.latest.nvlink_tx_bytes_per_s.value().map_or_else(
                || "\u{2013}".to_owned(),
                |v| format!("{:.0} GB/s", v.max(0.0) / 1.0e9),
            )
        };
        backing.push(("NVLink tx", nv_vals, MetricHue::Nvlink, nv_rd));
    }

    let pcie_vals = if gpu.capacity.pcie_capacity_bytes_per_s.is_some() {
        ring_tail_f32(&gpu.history.pcie_tx_util, samples)
    } else {
        let raw: Vec<f64> = gpu
            .history
            .pcie_tx_bytes_per_s
            .iter_last(samples)
            .map(|o| o.unwrap_or(0.0).max(0.0))
            .collect();
        let peak = raw.iter().copied().fold(1.0e9_f64, f64::max);
        #[expect(clippy::cast_possible_truncation)]
        raw.into_iter()
            .map(|v| ((v / peak).clamp(0.0, 1.0)) as f32)
            .collect()
    };
    let pcie_rd = if reconnecting {
        "\u{2013}".to_owned()
    } else {
        gpu.latest.pcie_tx_bytes_per_s.value().map_or_else(
            || "\u{2013}".to_owned(),
            |v| format!("{:.1} GB/s", v.max(0.0) / 1.0e9),
        )
    };
    backing.push(("PCIe \u{2191}", pcie_vals, MetricHue::Pcie, pcie_rd));

    let paired_nic = snap.and_then(|s| paired_nic_for_gpu(s, ctx.model.gpus(), gpu_pos));
    let total_nic_cap: f64 = snap.map_or(0.0, |s| {
        s.host
            .nics
            .iter()
            .filter_map(|n| n.rate_bytes_per_s.filter(|&r| r > 0.0))
            .sum::<f64>()
    });
    let host_nic_raw: Vec<f64> = ctx
        .model
        .host_history()
        .nic_tx_bytes_per_s
        .iter_last(samples)
        .map(|&v| v.max(0.0))
        .collect();
    let nic_denom = if total_nic_cap > 0.0 {
        total_nic_cap
    } else {
        host_nic_raw.iter().copied().fold(1.0e9_f64, f64::max)
    };
    #[expect(clippy::cast_possible_truncation)]
    let nic_vals: Vec<f32> = host_nic_raw
        .into_iter()
        .map(|v| ((v / nic_denom).clamp(0.0, 1.0)) as f32)
        .collect();
    let nic_rd = paired_nic.map_or_else(
        || "\u{2013}".to_owned(),
        |n| format!("{:.1} GB/s", n.tx_bytes_per_s.max(0.0) / 1.0e9),
    );
    backing.push(("NIC \u{2191}", nic_vals, MetricHue::Nic, nic_rd));

    let series: Vec<GraphSeries<'_>> = backing
        .iter()
        .map(|(name, vals, hue, rd)| GraphSeries::new(name, vals, *hue, rd))
        .collect();
    let lines = graph_stack(&series, gw, ih, lab, ctx.state.scheme, ctx.state.depth);

    let title_bold = Style::new().fg(pal.title).add_modifier(Modifier::BOLD);
    let dim_style = Style::new().fg(pal.dim);
    let title = [
        TitleSegment::keep(format!("traffic of gpu {}", gpu.index), title_bold),
        TitleSegment::droppable(
            " \u{b7} each graph scaled to its link's capacity",
            dim_style,
            1,
        ),
    ];
    ctx.panel_box(
        &title,
        &lines,
        width,
        box_height,
        PanelOpts::from_palette(&pal, bordered),
    )
}

/// Renders the interconnect links view of `body_height` rows and `width` columns.
pub(crate) fn render_links(
    ctx: &mut RenderCtx<'_>,
    width: usize,
    body_height: usize,
) -> Vec<CellLine> {
    let gpu_count = ctx.model.gpus().len();
    let has_nvlink = ctx.model.has_nvlink();
    let lk = allocate_links(width, body_height, gpu_count, has_nvlink);

    let mut out = Vec::with_capacity(body_height);
    out.extend(render_links_table_box(
        ctx,
        width,
        lk.table_rows,
        lk.bordered,
        has_nvlink,
    ));

    let sel_gpu = ctx.selected_gpu_state();

    if lk.per_link_bars_rows > 0
        && let Some((_, gpu)) = sel_gpu
    {
        out.extend(render_per_link_bars_box(
            ctx,
            gpu,
            width,
            lk.per_link_bars_rows,
            lk.bordered,
        ));
    }

    if lk.topology_rows > 0 {
        out.extend(render_topology_box(
            ctx,
            width,
            lk.topology_rows,
            lk.bordered,
            has_nvlink,
        ));
    }

    if lk.traffic_history_rows > 0
        && let Some((pos, gpu)) = sel_gpu
    {
        out.extend(render_traffic_box(
            ctx,
            pos,
            gpu,
            width,
            lk.traffic_history_rows,
            lk.bordered,
            has_nvlink,
        ));
    }

    out
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::model::Model;
    use crate::snapshot::{GpuSample, HostSample, NicSample, Snapshot, Topology};
    use crate::ui::{ColorDepth, ColorScheme};
    use crate::views::{ViewState, render_screen};

    #[test]
    fn aggregate_rates_do_not_imply_eighteen_measured_lanes() {
        let mut model = Model::new();
        model.ingest(Snapshot {
            gpus: (0..2)
                .map(|index| GpuSample {
                    index,
                    nvlink_tx_bytes_per_s: Reading::Value(12.0e9),
                    ..GpuSample::default()
                })
                .collect(),
            ..Snapshot::default()
        });
        let state = ViewState {
            view: crate::views::ViewId::Links,
            ..ViewState::default()
        };
        let text = render_screen(&model, &state, 140, 40)
            .lines
            .iter()
            .map(CellLine::plain_text)
            .collect::<String>();
        assert!(text.contains("12.0 GB/s"), "{text}");
        assert!(text.contains("Per-link data unavailable"));
        assert!(!text.contains("18 links"));
        assert!(!text.contains("One NVLink bridge"));
    }

    #[test]
    fn topology_lines_omit_trailing_dash_when_switch_has_no_matching_nics() {
        let snap = Snapshot {
            gpus: vec![
                GpuSample {
                    index: 0,
                    pci_bus_id: "0000:0f:00.0".to_owned(),
                    ..GpuSample::default()
                },
                GpuSample {
                    index: 1,
                    pci_bus_id: "0000:10:00.0".to_owned(),
                    ..GpuSample::default()
                },
                GpuSample {
                    index: 2,
                    pci_bus_id: "0000:41:00.0".to_owned(),
                    ..GpuSample::default()
                },
            ],
            host: HostSample {
                nics: vec![NicSample {
                    name: "mlx5_0".to_owned(),
                    ..NicSample::default()
                }],
                topology: Topology {
                    gpus: vec![
                        TopoEntry {
                            id: "0000:0f:00.0".to_owned(),
                            numa_node: Some(0),
                            switch: Some("sw-a".to_owned()),
                        },
                        TopoEntry {
                            id: "0000:10:00.0".to_owned(),
                            numa_node: Some(0),
                            switch: Some("sw-a".to_owned()),
                        },
                        TopoEntry {
                            id: "0000:41:00.0".to_owned(),
                            numa_node: Some(0),
                            switch: Some("sw-b".to_owned()),
                        },
                    ],
                    nics: vec![TopoEntry {
                        id: "mlx5_0".to_owned(),
                        numa_node: Some(0),
                        switch: Some("sw-a".to_owned()),
                    }],
                },
                ..HostSample::default()
            },
            ..Snapshot::default()
        };

        let mut model = Model::new();
        model.ingest(snap);
        let state = ViewState {
            view: crate::views::ViewId::Links,
            scheme: ColorScheme::Metric,
            depth: ColorDepth::TrueColor,
            ..ViewState::default()
        };
        let screen = render_screen(&model, &state, 120, 36);
        let text: Vec<String> = screen.lines.iter().map(CellLine::plain_text).collect();
        let Some(numa_line) = text.iter().find(|l| l.contains("NUMA 0")) else {
            panic!("NUMA 0 topology line not found");
        };

        assert!(
            numa_line
                .contains("GPU0 GPU1 \u{2500} PCIe sw 0 \u{2500} mlx5_0   GPU2 \u{2500} PCIe sw 1")
        );
        assert!(!numa_line.contains("PCIe sw 1 \u{2500}"));
    }

    #[test]
    fn topology_lines_fall_back_from_long_form_to_short_form_when_nics_overflow_width() {
        let snap = Snapshot {
            gpus: (0..4)
                .map(|i| GpuSample {
                    index: i,
                    pci_bus_id: format!("0000:0{i}:00.0"),
                    ..GpuSample::default()
                })
                .collect(),
            host: HostSample {
                nics: [
                    "enp21s0f0np0",
                    "enp24s0f0np0",
                    "enp71s0f0np0",
                    "enp74s0f0np0",
                ]
                .into_iter()
                .map(|name| NicSample {
                    name: name.to_owned(),
                    ..NicSample::default()
                })
                .collect(),
                topology: Topology {
                    gpus: (0..4)
                        .map(|i| TopoEntry {
                            id: format!("0000:0{i}:00.0"),
                            numa_node: Some(0),
                            switch: Some(format!("sw-{}", i / 2)),
                        })
                        .collect(),
                    nics: [
                        ("enp21s0f0np0", "sw-0"),
                        ("enp24s0f0np0", "sw-0"),
                        ("enp71s0f0np0", "sw-1"),
                        ("enp74s0f0np0", "sw-1"),
                    ]
                    .into_iter()
                    .map(|(id, sw)| TopoEntry {
                        id: id.to_owned(),
                        numa_node: Some(0),
                        switch: Some(sw.to_owned()),
                    })
                    .collect(),
                },
                ..HostSample::default()
            },
            ..Snapshot::default()
        };

        let mut model = Model::new();
        model.ingest(snap);
        let state = ViewState {
            view: crate::views::ViewId::Links,
            scheme: ColorScheme::Metric,
            depth: ColorDepth::TrueColor,
            ..ViewState::default()
        };
        // At width 92 (inner width 90 >= 86), long form with 12-char NIC names would exceed 90 cells,
        // so it falls back cleanly to short form (`→`) without truncating the second switch's NICs.
        let screen = render_screen(&model, &state, 92, 36);
        let text: Vec<String> = screen.lines.iter().map(CellLine::plain_text).collect();
        let Some(numa_line) = text.iter().find(|l| l.contains("NUMA 0")) else {
            panic!("NUMA 0 topology line not found");
        };
        assert!(numa_line.contains("GPU0 GPU1 \u{2192} enp21s0f0np0,enp24s0f0np0"));
        assert!(numa_line.contains("GPU2 GPU3 \u{2192} enp71s0f0np0,enp74s0f0np0"));
    }
}
