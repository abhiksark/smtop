// src/views/sweep.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Exhaustive 95,000+ render layout invariant sweep and degraded-state view tests.

#![cfg_attr(coverage_nightly, coverage(off))]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime};

use crate::cli::Scenario;
use crate::layout::ViewId;
use crate::model::{Model, TimelineMetric};
use crate::snapshot::{
    Capacity, Clocks, DcgmStatus, GpuProcess, GpuSample, Health, HostSample, NicKind, NicSample,
    ProcInfo, ProcessList, Profiling, Reading, Snapshot, TopoEntry, Topology, reasons,
};
use crate::source::Source;
use crate::source::demo::{DemoConfig, DemoSource};
use crate::ui::{CellLine, ColorDepth, ColorScheme, HitTarget};
use crate::views::{ScreenFrame, ViewState, render_screen};

const PREWARM_TICKS: usize = 320;
const GIB: u64 = 1 << 30;

const SWEEP_WIDTHS: [usize; 32] = [
    40, 41, 47, 53, 59, 60, 61, 67, 73, 79, 80, 85, 89, 90, 95, 96, 97, 103, 110, 119, 120, 129,
    130, 140, 150, 160, 169, 170, 171, 185, 200, 220,
];

const SWEEP_HEIGHTS: [usize; 17] = [
    10, 11, 12, 13, 15, 17, 19, 20, 21, 24, 28, 32, 36, 40, 48, 56, 60,
];

const ALL_VIEWS: [ViewId; 7] = [
    ViewId::Overview,
    ViewId::Timeline,
    ViewId::Links,
    ViewId::Processes,
    ViewId::Detail,
    ViewId::Why,
    ViewId::Alerts,
];

fn prewarm_demo_model(scenario: Scenario, gpus: u8, mig: bool) -> Model {
    let mut demo = DemoSource::new(DemoConfig {
        scenario,
        gpus,
        mig,
    });
    let mut model = Model::new();
    for _ in 0..PREWARM_TICKS {
        model.ingest(demo.sample().unwrap());
    }
    model
}

fn prewarm_no_job_gpu_model() -> Model {
    let mut demo = DemoSource::new(DemoConfig {
        scenario: Scenario::Train,
        gpus: 8,
        mig: false,
    });
    let mut model = Model::new();
    for _ in 0..PREWARM_TICKS {
        let mut snap = demo.sample().unwrap();
        if let Some(g3) = snap.gpus.iter_mut().find(|g| g.index == 3) {
            let free_uuid = g3.uuid.clone();
            g3.prof = Profiling {
                sm_active: Reading::Value(0.0),
                sm_occupancy: Reading::Value(0.0),
                tensor: Reading::Value(0.0),
                dram: Reading::Value(0.0),
                ..Profiling::default()
            };
            g3.gpu_util = Reading::Value(0.0);
            g3.fb_used_bytes = Reading::Value(0);
            if let ProcessList::Listed(ref mut list) = snap.processes {
                list.retain(|p| p.gpu_uuid != free_uuid);
            }
        }
        model.ingest(snap);
    }
    model
}

fn selections_for(gpu_count: u8) -> Vec<u32> {
    let n = u32::from(gpu_count);
    let mut out = vec![0, n / 2, n - 1];
    out.sort_unstable();
    out.dedup();
    out
}

fn parse_number_before(haystack: &str, prefix: &str, suffix: &str) -> Option<usize> {
    let start = haystack.find(prefix)? + prefix.len();
    let tail = &haystack[start..];
    let end = tail.find(suffix)?;
    tail[..end].parse::<usize>().ok()
}

fn is_blank_body_row(line: &CellLine) -> bool {
    let plain = line.plain_text();
    if plain.contains('\u{256d}') || plain.contains('\u{2570}') {
        return false;
    }
    line.spans.iter().all(|span| {
        span.style.bg.is_none()
            && span.text.chars().all(|ch| {
                ch.is_whitespace()
                    || matches!(
                        ch,
                        '\u{2502}'
                            | '\u{2503}'
                            | '\u{256d}'
                            | '\u{256e}'
                            | '\u{2570}'
                            | '\u{256f}'
                            | '\u{2500}'
                    )
            })
    })
}

fn max_blank_body_run(frame: &ScreenFrame) -> usize {
    if frame.lines.len() <= 3 {
        return 0;
    }
    let body = &frame.lines[2..frame.lines.len() - 1];
    let mut run = 0_usize;
    let mut best = 0_usize;
    for line in body {
        if is_blank_body_row(line) {
            run += 1;
            best = best.max(run);
        } else {
            run = 0;
        }
    }
    best
}

fn assert_frame_invariants(
    frame: &ScreenFrame,
    model: &Model,
    state: &ViewState,
    w: usize,
    h: usize,
    tag: &str,
) {
    let view = state.view;
    let sel = state.selected_gpu;
    assert_eq!(frame.lines.len(), h, "{tag}: expected {h} lines");
    for (row_idx, line) in frame.lines.iter().enumerate() {
        assert_eq!(
            line.cell_width(),
            w,
            "{tag}: row {row_idx} width {} != {w}",
            line.cell_width()
        );
    }

    assert!(
        frame.cuts.is_empty(),
        "{tag}: unexpected horizontal cuts: {:?}",
        frame.cuts
    );
    assert!(
        frame.vertical_overflows.is_empty(),
        "{tag}: unexpected vertical overflows: {:?}",
        frame.vertical_overflows
    );

    let full_text: String = frame
        .lines
        .iter()
        .map(CellLine::plain_text)
        .collect::<Vec<_>>()
        .join("\n");
    if matches!(view, ViewId::Overview | ViewId::Timeline | ViewId::Links) {
        assert!(
            full_text.contains('\u{25b8}'),
            "{tag}: selected GPU chevron missing"
        );
    }
    if view == ViewId::Detail {
        let needle = format!("gpu {sel}");
        assert!(
            full_text.contains(&needle),
            "{tag}: detail title missing `{needle}`"
        );
    }

    let alert_total = model.alerts().len();
    let alert_row = frame.lines[1].plain_text();
    if alert_total == 0 {
        assert!(
            alert_row.contains("nothing unusual"),
            "{tag}: expected healthy alert line, got `{alert_row}`"
        );
    } else {
        if view == ViewId::Alerts {
            let selected = &model.alerts()[state.selected_alert.min(alert_total - 1)];
            let marker = frame
                .lines
                .iter()
                .find(|line| line.plain_text().contains("▸▲"));
            assert_eq!(
                marker.and_then(|line| line.hit_at(2)),
                Some(HitTarget::OpenGpu(selected.gpu_index)),
                "{tag}: selected alert marker missing or points to a different GPU"
            );
        }
        let shown = alert_row.chars().filter(|&c| c == '\u{25b2}').count();
        let more = parse_number_before(&alert_row, "+", " more").unwrap_or(0);
        let collapsed = parse_number_before(&alert_row, "\u{25b2} ", " alerts")
            .or_else(|| parse_number_before(&alert_row, "\u{25b2} ", " cleared"))
            .unwrap_or(0);
        assert!(
            shown + more == alert_total || collapsed == alert_total,
            "{tag}: alert count mismatch total={alert_total} shown={shown} more={more} collapsed={collapsed} row=`{alert_row}`"
        );
    }

    if matches!(
        view,
        ViewId::Overview | ViewId::Timeline | ViewId::Links | ViewId::Detail
    ) {
        let dead_run = max_blank_body_run(frame);
        assert!(
            dead_run <= 3,
            "{tag}: dead blank row run {dead_run} > 3\n{full_text}"
        );
    }
}

#[test]
fn full_95k_layout_invariant_sweep() {
    let start = Instant::now();
    let configs = [(1_u8, false), (2, false), (4, false), (8, false), (8, true)];
    let scenarios = [Scenario::Train, Scenario::Infer];

    let mut cases: Vec<(String, Model, Vec<u32>)> = Vec::with_capacity(11);
    for &(gpus, mig) in &configs {
        for &scenario in &scenarios {
            let label = format!("N={gpus}{} {scenario:?}", if mig { "+mig" } else { "" });
            cases.push((
                label,
                prewarm_demo_model(scenario, gpus, mig),
                selections_for(gpus),
            ));
        }
    }
    let no_job_model = prewarm_no_job_gpu_model();
    assert!(no_job_model.job_for_gpu(3).is_none());
    cases.push(("N=8+free_gpu3 Train".to_owned(), no_job_model, vec![3]));

    let render_count = AtomicUsize::new(0);

    std::thread::scope(|scope| {
        for (case_label, model, selections) in &cases {
            let counter = &render_count;
            scope.spawn(move || {
                let mut local = 0_usize;
                let mut state = ViewState {
                    clock: "12:34:56".to_owned(),
                    ..ViewState::default()
                };
                for &sel in selections {
                    state.selected_gpu = sel;
                    state.selected_alert = usize::try_from(sel).unwrap();
                    for &view in &ALL_VIEWS {
                        state.view = view;
                        for &w in &SWEEP_WIDTHS {
                            for &h in &SWEEP_HEIGHTS {
                                let frame = render_screen(model, &state, w, h);
                                let tag = format!("{view:?} {w}x{h} {case_label} sel={sel}");
                                assert_frame_invariants(&frame, model, &state, w, h, &tag);
                                local += 1;
                            }
                        }
                    }
                }
                counter.fetch_add(local, Ordering::Relaxed);
            });
        }
    });

    let ref_model = &cases[0].1;
    let default_state = ViewState::default();
    let mut small_renders = 0_usize;
    for w in (20..40).step_by(3) {
        for h in 4..10 {
            let frame = render_screen(ref_model, &default_state, w, h);
            small_renders += 1;
            assert_eq!(frame.lines.len(), h);
            assert!(frame.cuts.is_empty());
            assert!(frame.vertical_overflows.is_empty());
            for line in &frame.lines {
                assert_eq!(line.cell_width(), w);
            }
            let txt: String = frame
                .lines
                .iter()
                .map(CellLine::plain_text)
                .collect::<Vec<_>>()
                .join("\n");
            assert!(txt.contains("smtop needs at least"));
            assert!(txt.contains("40 \u{d7} 10"));
            assert!(txt.contains(&format!("now {w} \u{d7} {h}")));
        }
    }

    let total_renders = render_count.load(Ordering::Relaxed) + small_renders;
    let elapsed = start.elapsed();
    assert!(
        total_renders >= 91_434,
        "expected >= 91,434 renders, ran {total_renders}"
    );
    eprintln!(
        "layout sweep passed: {total_renders} renders in {:.2}s",
        elapsed.as_secs_f64()
    );
}

fn build_pcie_degraded_gpus(dcgm: DcgmStatus, xid: Reading<u64>) -> Vec<GpuSample> {
    let paused = matches!(
        dcgm,
        DcgmStatus::ProfilingPaused | DcgmStatus::ProfilingReleased
    );
    (0..4_u32)
        .map(|idx| GpuSample {
            index: idx,
            uuid: format!("GPU-pcie-{idx}"),
            name: "NVIDIA H100 PCIe".to_owned(),
            pci_bus_id: format!("0000:{:02x}:00.0", 0x10 + idx * 0x20),
            nvml_visible: idx != 3,
            prof: if paused {
                Profiling::default()
            } else {
                Profiling {
                    sm_active: Reading::Value(0.82),
                    sm_occupancy: Reading::Value(0.35),
                    tensor: Reading::Value(0.85),
                    dram: Reading::Value(0.50),
                    tensor_hmma: Reading::Value(0.15),
                    tensor_imma: Reading::Value(0.05),
                    tensor_dfma: Reading::Unsupported,
                    fp16: Reading::Value(0.10),
                    fp32: Reading::Value(0.20),
                    fp64: Reading::Unsupported,
                    int: Reading::Value(0.12),
                    ..Profiling::default()
                }
            },
            pcie_tx_bytes_per_s: Reading::Value(8.4e9),
            pcie_rx_bytes_per_s: Reading::Value(4.2e9),
            nvlink_tx_bytes_per_s: Reading::Unsupported,
            nvlink_rx_bytes_per_s: Reading::Unsupported,
            links: Vec::new(),
            clocks: Clocks {
                sm_mhz: Reading::Value(1620),
                sm_max_mhz: Reading::Value(1755),
                mem_max_mhz: Reading::Value(2619),
                event_reasons: Reading::Value(if idx == 1 {
                    reasons::SW_THERMAL | reasons::HW_SLOWDOWN
                } else {
                    0
                }),
            },
            gpu_temp_c: Reading::Value(if idx == 1 { 86.0 } else { 65.0 }),
            mem_temp_c: Reading::Value(70.0),
            power_w: Reading::Value(320.0),
            power_limit_w: Reading::Value(350.0),
            gpu_util: Reading::Value(0.95),
            fb_total_bytes: Reading::Value(80 * GIB),
            fb_used_bytes: Reading::Value(60 * GIB),
            health: Health {
                xid_last: if idx == 0 { xid } else { Reading::Value(48) },
                ecc_dbe_total: Reading::Value(u64::from(idx == 2)),
                ecc_sbe_total: Reading::Value(3),
                retired_pages_pending: Reading::Value(idx == 1),
                remapped_rows_uncorrectable: Reading::Value(u64::from(idx == 2)),
                row_remap_failure: Reading::Value(idx == 2),
                pcie_gen: Reading::Value(5),
                pcie_width: Reading::Value(16),
                pcie_replays: Reading::Value(u64::from(idx == 1) * 4),
            },
            caps: Capacity {
                nvlink_active_links: None,
                nvlink_link_speed_mbps: None,
                mem_bus_width_bits: if idx == 3 { None } else { Some(5120) },
            },
            ..GpuSample::default()
        })
        .collect()
}

fn build_pcie_degraded_snapshot(
    sec: u64,
    dcgm: DcgmStatus,
    xid: Reading<u64>,
    procs: ProcessList,
) -> Snapshot {
    Snapshot {
        taken_at: SystemTime::UNIX_EPOCH + Duration::from_secs(sec),
        dcgm,
        hostname: "pcie-node".to_owned(),
        gpus: build_pcie_degraded_gpus(dcgm, xid),
        processes: procs,
        host: HostSample {
            cores: 64,
            cpu_busy: 0.42,
            ram_used_bytes: 128 * GIB,
            ram_total_bytes: 512 * GIB,
            disk_read_bytes_per_s: 0.4e9,
            disk_write_bytes_per_s: 0.2e9,
            nics: vec![
                NicSample {
                    name: "enp16s0".to_owned(),
                    kind: NicKind::Ethernet,
                    tx_bytes_per_s: 1.5e9,
                    rx_bytes_per_s: 1.2e9,
                    rate_bytes_per_s: None,
                },
                NicSample {
                    name: "enp80s0".to_owned(),
                    kind: NicKind::Ethernet,
                    tx_bytes_per_s: 1.1e9,
                    rx_bytes_per_s: 0.9e9,
                    rate_bytes_per_s: None,
                },
            ],
            procs: vec![ProcInfo {
                pid: 5500,
                ppid: 1,
                uid: None,
                user: None,
                comm: String::new(),
                cmdline: None,
                start_ticks: 500,
                cpu_cores: 1.2,
                rss_bytes: None,
                container: None,
                local_rank: None,
            }],
            topology: Topology {
                gpus: vec![
                    TopoEntry {
                        id: "0000:10:00.0".to_owned(),
                        numa_node: Some(0),
                        switch: None,
                    },
                    TopoEntry {
                        id: "0000:30:00.0".to_owned(),
                        numa_node: Some(1),
                        switch: None,
                    },
                    TopoEntry {
                        id: "0000:50:00.0".to_owned(),
                        numa_node: Some(2),
                        switch: None,
                    },
                    TopoEntry {
                        id: "0000:70:00.0".to_owned(),
                        numa_node: None,
                        switch: None,
                    },
                ],
                nics: vec![
                    TopoEntry {
                        id: "enp16s0".to_owned(),
                        numa_node: Some(0),
                        switch: None,
                    },
                    TopoEntry {
                        id: "enp80s0".to_owned(),
                        numa_node: Some(1),
                        switch: None,
                    },
                ],
            },
        },
    }
}

fn assert_degraded_matrix(degraded: &Model, dcgm: DcgmStatus) {
    for scheme in [ColorScheme::Metric, ColorScheme::Heat, ColorScheme::State] {
        for depth in [ColorDepth::TrueColor, ColorDepth::Ansi256] {
            for metric in TimelineMetric::ALL {
                for &view in &ALL_VIEWS {
                    for sel in 0..4_u32 {
                        let st = ViewState {
                            view,
                            selected_gpu: sel,
                            timeline_metric: metric,
                            scheme,
                            depth,
                            paused: sel == 1,
                            clock: "23:59:59".to_owned(),
                            stack: vec![ViewId::Overview],
                            selected_alert: usize::try_from(sel).unwrap(),
                            show_media: sel % 2 == 1,
                        };
                        for &(w, h) in &[(40, 10), (80, 24), (120, 36), (185, 48)] {
                            let frame = render_screen(degraded, &st, w, h);
                            assert_eq!(frame.lines.len(), h);
                            assert!(
                                frame.cuts.is_empty(),
                                "{dcgm:?} {view:?} {w}x{h} sel={sel}: {:?}",
                                frame.cuts
                            );
                            assert!(
                                frame.vertical_overflows.is_empty(),
                                "{dcgm:?} {view:?} {w}x{h} sel={sel}: {:?}",
                                frame.vertical_overflows
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn degraded_pcie_fp8_nvml_paused_and_color_schemes_render_cleanly() {
    let empty_model = Model::new();
    for &view in &ALL_VIEWS {
        let st = ViewState {
            view,
            ..ViewState::default()
        };
        let frame = render_screen(&empty_model, &st, 80, 24);
        assert_eq!(frame.lines.len(), 24);
        assert!(frame.cuts.is_empty(), "empty {view:?}: {:?}", frame.cuts);
        assert!(frame.vertical_overflows.is_empty());
    }

    let mut degraded = Model::new();
    let listed = ProcessList::Listed(vec![
        GpuProcess {
            pid: 5500,
            gpu_uuid: "GPU-pcie-0".to_owned(),
            used_bytes: Some(24 * GIB),
            share: Some(0.55),
            ..Default::default()
        },
        GpuProcess {
            pid: 9999,
            gpu_uuid: "GPU-pcie-1".to_owned(),
            ..Default::default()
        },
    ]);

    degraded.ingest(build_pcie_degraded_snapshot(
        1,
        DcgmStatus::Connected,
        Reading::Blank,
        listed.clone(),
    ));
    degraded.ingest(build_pcie_degraded_snapshot(
        2,
        DcgmStatus::Connected,
        Reading::Value(79),
        listed.clone(),
    ));
    assert!(!degraded.has_nvlink());
    assert!(
        degraded
            .gpu(0)
            .unwrap()
            .capacity
            .tensor_fp8_or_other
            .is_some()
    );

    let detail_fp8 = render_screen(
        &degraded,
        &ViewState {
            view: ViewId::Detail,
            selected_gpu: 0,
            ..ViewState::default()
        },
        120,
        36,
    );
    assert!(detail_fp8.cuts.is_empty());
    assert!(detail_fp8.vertical_overflows.is_empty());
    let detail_txt: String = detail_fp8
        .lines
        .iter()
        .map(CellLine::plain_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(detail_txt.contains("FP8+"), "{detail_txt}");

    let procs_hidden = render_screen(
        &degraded,
        &ViewState {
            view: ViewId::Processes,
            selected_gpu: 3,
            ..ViewState::default()
        },
        100,
        28,
    );
    assert!(procs_hidden.cuts.is_empty());
    let procs_txt: String = procs_hidden
        .lines
        .iter()
        .map(CellLine::plain_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(procs_txt.contains("Process list incomplete for GPU 3"));

    for (dcgm, procs_mode) in [
        (DcgmStatus::Connected, listed),
        (DcgmStatus::ProfilingPaused, ProcessList::Unavailable),
        (DcgmStatus::Reconnecting, ProcessList::Unavailable),
    ] {
        degraded.ingest(build_pcie_degraded_snapshot(
            10,
            dcgm,
            Reading::Value(79),
            procs_mode,
        ));
        assert_degraded_matrix(&degraded, dcgm);
    }
}

#[test]
fn media_views_render_with_zero_cuts_across_all_sweep_dimensions() {
    let model = prewarm_demo_model(Scenario::Infer, 8, true);
    for &view in &[ViewId::Overview, ViewId::Detail, ViewId::Processes] {
        for &w in &SWEEP_WIDTHS {
            for &h in &SWEEP_HEIGHTS {
                let st = ViewState {
                    view,
                    selected_gpu: 2,
                    show_media: true,
                    ..ViewState::default()
                };
                let frame = render_screen(&model, &st, w, h);
                assert_eq!(frame.lines.len(), h);
                assert!(
                    frame.cuts.is_empty(),
                    "media {view:?} {w}x{h}: {:?}",
                    frame.cuts
                );
                assert!(
                    frame.vertical_overflows.is_empty(),
                    "media {view:?} {w}x{h}: {:?}",
                    frame.vertical_overflows
                );
            }
        }
    }
}
