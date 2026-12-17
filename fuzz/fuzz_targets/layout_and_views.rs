// fuzz/fuzz_targets/layout_and_views.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

#![no_main]

use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;
use smtop::cli::Scenario;
use smtop::layout::{ViewId, is_too_small};
use smtop::model::{Model, TimelineMetric};
use smtop::source::Source;
use smtop::source::demo::{DemoConfig, DemoSource};
use smtop::ui::{ColorDepth, ColorScheme};
use smtop::views::{ViewState, render_screen};

fn demo_models() -> &'static (Model, Model) {
    static MODELS: OnceLock<(Model, Model)> = OnceLock::new();
    MODELS.get_or_init(|| {
        let mut train_src = DemoSource::new(DemoConfig {
            scenario: Scenario::Train,
            gpus: 4,
            mig: false,
        });
        let mut train = Model::new();
        for _ in 0..16 {
            if let Ok(snap) = train_src.sample() {
                train.ingest(snap);
            }
        }

        let mut infer_src = DemoSource::new(DemoConfig {
            scenario: Scenario::Infer,
            gpus: 4,
            mig: true,
        });
        let mut infer = Model::new();
        for _ in 0..16 {
            if let Ok(snap) = infer_src.sample() {
                infer.ingest(snap);
            }
        }
        (train, infer)
    })
}

const VIEWS: [ViewId; 7] = [
    ViewId::Overview,
    ViewId::Timeline,
    ViewId::Links,
    ViewId::Processes,
    ViewId::Detail,
    ViewId::Why,
    ViewId::Alerts,
];

const SCHEMES: [ColorScheme; 3] = [ColorScheme::Metric, ColorScheme::Heat, ColorScheme::State];

fuzz_target!(|data: &[u8]| {
    let &[b0, b1, b2, b3, b4, b5, b6, b7, ref rest @ ..] = data else {
        return;
    };

    let (train, infer) = demo_models();
    let model = if b0 & 1 == 0 { train } else { infer };
    let width = usize::from(b1) % 241;
    let height = usize::from(b2) % 81;
    let view = VIEWS[usize::from(b3) % VIEWS.len()];
    let parent = VIEWS[usize::from(b4) % 4];
    let timeline_metric = TimelineMetric::ALL[usize::from(b5) % TimelineMetric::ALL.len()];
    let scheme = SCHEMES[usize::from(b6) % SCHEMES.len()];
    let depth = if b0 & 2 == 0 {
        ColorDepth::TrueColor
    } else {
        ColorDepth::Ansi256
    };
    let paused = b0 & 4 != 0;
    let custom_clock = b0 & 8 != 0;
    let clock = if custom_clock {
        String::from_utf8_lossy(rest.get(..32.min(rest.len())).unwrap_or(b"12:34:56")).into_owned()
    } else {
        "12:34:56".to_owned()
    };

    let state = ViewState {
        view,
        stack: vec![parent],
        selected_gpu: u32::from(b7 % 10),
        timeline_metric,
        scheme,
        depth,
        paused,
        clock,
        selected_alert: usize::from(b7),
        show_media: b0 & 16 != 0,
    };

    let frame = render_screen(model, &state, width, height);
    assert_eq!(frame.lines.len(), height);
    if !custom_clock && !is_too_small(width, height) {
        assert!(
            frame.cuts.is_empty(),
            "cuts at {width}x{height}: {:?}",
            frame.cuts
        );
        assert!(
            frame.vertical_overflows.is_empty(),
            "overflows at {width}x{height}: {:?}",
            frame.vertical_overflows
        );
    }
    let _ = frame.to_ratatui_lines();
    let _ = frame.hit_at(u16::from(b4), u16::from(b5));
});
