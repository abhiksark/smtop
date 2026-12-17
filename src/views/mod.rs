// src/views/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Pure terminal-independent view state, view stack navigation, and rendering for all 7 screens.

pub mod alerts;
pub mod chrome;
pub mod detail;
pub mod format;
pub mod links;
pub mod overview;
pub mod procs;
pub mod timeline;
pub mod why;

#[cfg(test)]
mod sweep;

use ratatui::text::Line;

use crate::layout::{ViewId, body_height, is_too_small};
use crate::model::{GpuState, Model, TimelineMetric};
use crate::ui::{
    CellLine, ColorDepth, ColorScheme, HitTarget, Palette, PanelOpts, TitleSegment,
    VerticalOverflow, fit_line_checked, hjoin_checked, merge_adjacent, panel_box_checked,
};

/// Interactive view stack and display preferences passed to [`render_screen`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewState {
    /// Active top-of-stack view.
    pub view: ViewId,
    /// Parent views saved beneath `Detail`, `Why`, or `Alerts`.
    pub stack: Vec<ViewId>,
    /// Selected `DCGM` `GPU` index (mapped cleanly onto available `model.gpus()`).
    pub selected_gpu: u32,
    /// Active metric displayed in the `Timeline` view.
    pub timeline_metric: TimelineMetric,
    /// Active value-to-color mapping scheme.
    pub scheme: ColorScheme,
    /// Output terminal color depth.
    pub depth: ColorDepth,
    /// Whether the live display is paused.
    pub paused: bool,
    /// Formatted wall-clock readout (`"HH:MM:SS"`) rendered in the header.
    pub clock: String,
    /// Highlighted alert index inside [`ViewId::Alerts`] (`0`-based).
    pub selected_alert: usize,
    /// Whether optional video encoder/decoder (`NVENC`/`NVDEC`) utilization is shown.
    pub show_media: bool,
}

impl Default for ViewState {
    fn default() -> Self {
        Self {
            view: ViewId::Overview,
            stack: Vec::new(),
            selected_gpu: 0,
            timeline_metric: TimelineMetric::SmActive,
            scheme: ColorScheme::Metric,
            depth: ColorDepth::TrueColor,
            paused: false,
            clock: "00:00:00".to_owned(),
            selected_alert: 0,
            show_media: false,
        }
    }
}

impl ViewState {
    /// Returns the top-level tab (`Overview`, `Timeline`, `Links`, or `Processes`) highlighted
    /// in the header bar for the current view stack.
    #[must_use]
    pub fn active_tab(&self) -> ViewId {
        match self.view {
            ViewId::Overview | ViewId::Timeline | ViewId::Links | ViewId::Processes => self.view,
            ViewId::Detail | ViewId::Why | ViewId::Alerts => self
                .stack
                .iter()
                .copied()
                .find(|v| {
                    matches!(
                        v,
                        ViewId::Overview | ViewId::Timeline | ViewId::Links | ViewId::Processes
                    )
                })
                .unwrap_or(ViewId::Overview),
        }
    }

    /// Toggles optional video encoder/decoder (`NVENC`/`NVDEC`) visibility.
    pub const fn toggle_media(&mut self) {
        self.show_media = !self.show_media;
    }

    /// Switches directly to a top-level view (`1`..=`4`) and clears the view stack.
    pub fn select_view(&mut self, view: ViewId) {
        self.view = view;
        self.stack.clear();
    }

    /// Pushes the current view onto [`Self::stack`] and transitions to `view` when different.
    pub fn push_view(&mut self, view: ViewId) {
        if self.view != view {
            self.stack.push(self.view);
            self.view = view;
        }
    }

    /// Pops and restores the most recent view from [`Self::stack`], returning `false` when empty.
    pub fn pop_view(&mut self) -> bool {
        if let Some(prev) = self.stack.pop() {
            self.view = prev;
            true
        } else {
            false
        }
    }

    /// Toggles an overlay view (`Why` or `Alerts`), popping back when already active.
    pub fn toggle_overlay(&mut self, overlay: ViewId) {
        if self.view == overlay {
            if !self.pop_view() {
                self.view = ViewId::Overview;
            }
        } else {
            self.push_view(overlay);
        }
    }

    /// Selects `gpu_index` and opens [`ViewId::Detail`], replacing any active `Why`/`Alerts` overlay.
    pub fn open_gpu(&mut self, gpu_index: u32) {
        self.selected_gpu = gpu_index;
        if matches!(self.view, ViewId::Why | ViewId::Alerts) && !self.pop_view() {
            self.view = ViewId::Overview;
        }
        self.push_view(ViewId::Detail);
    }

    /// Handles a mouse click on a `GPU` row: selects `gpu_index`, or opens [`ViewId::Detail`]
    /// when `gpu_index` is already selected.
    pub fn click_gpu_row(&mut self, gpu_index: u32) {
        if self.selected_gpu == gpu_index && self.view != ViewId::Detail {
            self.push_view(ViewId::Detail);
        } else {
            self.selected_gpu = gpu_index;
        }
    }

    /// Advances [`Self::selected_gpu`] forward modulo `gpu_count`.
    pub fn select_next_gpu(&mut self, gpu_count: usize) {
        let Ok(n) = u32::try_from(gpu_count) else {
            return;
        };
        if n == 0 {
            self.selected_gpu = 0;
        } else {
            self.selected_gpu = (self.selected_gpu % n + 1) % n;
        }
    }

    /// Moves [`Self::selected_gpu`] backward modulo `gpu_count`.
    pub fn select_prev_gpu(&mut self, gpu_count: usize) {
        let Ok(n) = u32::try_from(gpu_count) else {
            return;
        };
        if n == 0 {
            self.selected_gpu = 0;
        } else {
            self.selected_gpu = (self.selected_gpu % n + n - 1) % n;
        }
    }

    /// Advances [`Self::timeline_metric`] to the next metric, skipping `NVLink` when `!has_nvlink`.
    pub fn cycle_metric(&mut self, has_nvlink: bool) {
        self.timeline_metric = self.timeline_metric.next(has_nvlink);
    }

    /// Cycles [`Self::scheme`] to the next [`ColorScheme`].
    pub fn cycle_scheme(&mut self) {
        self.scheme = self.scheme.next();
    }
}

/// Complete rendered terminal frame of exact `width × height` cells plus layout diagnostics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScreenFrame {
    /// Rendered terminal rows (`height` lines of `width` display cells each).
    pub lines: Vec<CellLine>,
    /// Non-whitespace horizontal text truncations lacking intentional `clip_ok`.
    pub cuts: Vec<String>,
    /// Unintended panel or screen body vertical overflows.
    pub vertical_overflows: Vec<VerticalOverflow>,
}

impl ScreenFrame {
    /// Converts every line in this frame into an owned `ratatui` [`Line`].
    #[must_use]
    pub fn to_ratatui_lines(&self) -> Vec<Line<'static>> {
        self.lines.iter().map(CellLine::to_ratatui_line).collect()
    }

    /// Looks up the interactive [`HitTarget`] at zero-based terminal coordinates `(col, row)`.
    #[must_use]
    pub fn hit_at(&self, col: u16, row: u16) -> Option<HitTarget> {
        self.lines
            .get(usize::from(row))
            .and_then(|line| line.hit_at(usize::from(col)))
    }
}

pub(crate) struct RenderCtx<'a> {
    pub(crate) model: &'a Model,
    pub(crate) state: &'a ViewState,
    pub(crate) palette: Palette,
    pub(crate) selected_gpu: u32,
    pub(crate) cuts: Vec<String>,
    pub(crate) vertical_overflows: Vec<VerticalOverflow>,
}

impl<'a> RenderCtx<'a> {
    fn new(model: &'a Model, state: &'a ViewState) -> Self {
        let palette = Palette::new(state.depth);
        let selected_gpu = resolve_selected_gpu(model, state.selected_gpu)
            .map_or(state.selected_gpu, |(_, g)| g.index);
        Self {
            model,
            state,
            palette,
            selected_gpu,
            cuts: Vec::new(),
            vertical_overflows: Vec::new(),
        }
    }

    pub(crate) fn selected_gpu_state(&self) -> Option<(usize, &'a GpuState)> {
        resolve_selected_gpu(self.model, self.selected_gpu)
    }

    pub(crate) fn panel_box(
        &mut self,
        title: &[TitleSegment],
        lines: &[CellLine],
        width: usize,
        height: usize,
        opts: PanelOpts,
    ) -> Vec<CellLine> {
        let (out, report) = panel_box_checked(title, lines, width, height, opts);
        self.cuts.extend(report.horizontal_cuts);
        if let Some(vo) = report.vertical_overflow {
            self.vertical_overflows.push(vo);
        }
        out
    }

    pub(crate) fn hjoin(&mut self, blocks: &[(usize, Vec<CellLine>)]) -> Vec<CellLine> {
        let (out, cuts) = hjoin_checked(blocks);
        self.cuts.extend(cuts);
        out
    }
}

fn resolve_selected_gpu(model: &Model, requested: u32) -> Option<(usize, &GpuState)> {
    let gpus = model.gpus();
    if gpus.is_empty() {
        return None;
    }
    if let Some(found) = gpus.iter().enumerate().find(|(_, g)| g.index == requested) {
        return Some(found);
    }
    let clamped = usize::try_from(requested)
        .unwrap_or(gpus.len() - 1)
        .min(gpus.len() - 1);
    Some((clamped, &gpus[clamped]))
}

/// Renders the entire `TUI` screen of `height` rows and `width` columns purely from `model` and `state`.
#[must_use]
pub fn render_screen(model: &Model, state: &ViewState, width: usize, height: usize) -> ScreenFrame {
    let palette = Palette::new(state.depth);
    if is_too_small(width, height) {
        let raw = chrome::render_too_small(width, height, &palette);
        let mut lines = Vec::with_capacity(height);
        let mut cuts = Vec::new();
        for line in raw {
            let (fitted, line_cuts) = fit_line_checked(&line, width);
            cuts.extend(line_cuts);
            lines.push(merge_adjacent(fitted));
        }
        return ScreenFrame {
            lines,
            cuts,
            vertical_overflows: Vec::new(),
        };
    }

    let mut ctx = RenderCtx::new(model, state);
    let bh = body_height(height);
    let mut body = match state.view {
        ViewId::Overview => overview::render_overview(&mut ctx, width, bh),
        ViewId::Timeline => timeline::render_timeline(&mut ctx, width, bh),
        ViewId::Links => links::render_links(&mut ctx, width, bh),
        ViewId::Processes => procs::render_processes(&mut ctx, width, bh),
        ViewId::Detail => detail::render_detail(&mut ctx, width, bh),
        ViewId::Why => why::render_why(&mut ctx, width, bh),
        ViewId::Alerts => alerts::render_alerts(&mut ctx, width, bh),
    };

    if body.len() > bh {
        ctx.vertical_overflows.push(VerticalOverflow {
            content_lines: body.len(),
            inner_height: bh,
        });
        body.truncate(bh);
    }
    while body.len() < bh {
        body.push(CellLine::default());
    }

    let header = chrome::render_header(model, state, ctx.selected_gpu, width, &palette);
    let alert_line = chrome::render_alert_line(model, width, &palette);
    let footer = chrome::render_footer(width, &palette);

    let mut lines = Vec::with_capacity(height);
    for raw_line in std::iter::once(header)
        .chain(std::iter::once(alert_line))
        .chain(body)
        .chain(std::iter::once(footer))
    {
        let (fitted, line_cuts) = fit_line_checked(&raw_line, width);
        ctx.cuts.extend(line_cuts);
        lines.push(merge_adjacent(fitted));
    }

    ScreenFrame {
        lines,
        cuts: ctx.cuts,
        vertical_overflows: ctx.vertical_overflows,
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::cli::Scenario;
    use crate::source::Source;
    use crate::source::demo::{DemoConfig, DemoSource};

    #[test]
    fn view_state_navigation_stack_overlays_and_cycles() {
        let mut st = ViewState::default();
        assert_eq!(st.view, ViewId::Overview);
        assert_eq!(st.scheme, ColorScheme::Metric);
        assert_eq!(st.depth, ColorDepth::TrueColor);
        assert_eq!(st.active_tab(), ViewId::Overview);
        assert!(!st.pop_view());

        st.select_view(ViewId::Timeline);
        assert_eq!(st.view, ViewId::Timeline);
        assert_eq!(st.active_tab(), ViewId::Timeline);

        st.push_view(ViewId::Detail);
        st.push_view(ViewId::Detail);
        assert_eq!(st.view, ViewId::Detail);
        assert_eq!(st.stack, vec![ViewId::Timeline]);
        assert_eq!(st.active_tab(), ViewId::Timeline);

        st.toggle_overlay(ViewId::Why);
        assert_eq!(st.view, ViewId::Why);
        assert_eq!(st.active_tab(), ViewId::Timeline);
        st.toggle_overlay(ViewId::Why);
        assert_eq!(st.view, ViewId::Detail);

        // Toggling off an overlay with an empty stack falls back to Overview.
        let mut orphan_why = ViewState {
            view: ViewId::Why,
            ..ViewState::default()
        };
        orphan_why.toggle_overlay(ViewId::Why);
        assert_eq!(orphan_why.view, ViewId::Overview);

        // open_gpu from Alerts pops the overlay and pushes Detail.
        st.toggle_overlay(ViewId::Alerts);
        st.open_gpu(6);
        assert_eq!(st.selected_gpu, 6);
        assert_eq!(st.view, ViewId::Detail);

        let mut orphan_alerts = ViewState {
            view: ViewId::Alerts,
            ..ViewState::default()
        };
        orphan_alerts.open_gpu(2);
        assert_eq!(orphan_alerts.view, ViewId::Detail);
        assert_eq!(orphan_alerts.selected_gpu, 2);

        // click_gpu_row selects first, then drills into Detail on second click.
        st.select_view(ViewId::Overview);
        st.click_gpu_row(3);
        assert_eq!(st.selected_gpu, 3);
        assert_eq!(st.view, ViewId::Overview);
        st.click_gpu_row(3);
        assert_eq!(st.view, ViewId::Detail);

        // GPU wrapping and 0-GPU safety.
        st.selected_gpu = 0;
        st.select_prev_gpu(4);
        assert_eq!(st.selected_gpu, 3);
        st.select_next_gpu(4);
        assert_eq!(st.selected_gpu, 0);
        st.select_next_gpu(0);
        assert_eq!(st.selected_gpu, 0);
        st.select_prev_gpu(0);
        assert_eq!(st.selected_gpu, 0);

        // Metric and color scheme cycling.
        st.cycle_metric(false);
        assert_eq!(st.timeline_metric, TimelineMetric::Tensor);
        st.cycle_metric(false);
        assert_eq!(st.timeline_metric, TimelineMetric::Hbm);
        st.cycle_metric(false);
        assert_eq!(st.timeline_metric, TimelineMetric::Power);

        st.cycle_scheme();
        assert_eq!(st.scheme, ColorScheme::Heat);
        st.cycle_scheme();
        assert_eq!(st.scheme, ColorScheme::State);
        st.cycle_scheme();
        assert_eq!(st.scheme, ColorScheme::Metric);
    }

    #[test]
    fn screen_frame_converts_to_ratatui_and_resolves_mouse_hits() {
        let mut demo = DemoSource::new(DemoConfig {
            scenario: Scenario::Train,
            gpus: 4,
            mig: false,
        });
        let mut model = Model::new();
        for _ in 0..20 {
            model.ingest(demo.sample().unwrap());
        }
        let st = ViewState {
            selected_gpu: 99,
            ..ViewState::default()
        };
        let frame = render_screen(&model, &st, 120, 36);
        assert_eq!(frame.lines.len(), 36);
        assert!(frame.cuts.is_empty());
        assert!(frame.vertical_overflows.is_empty());
        assert_eq!(frame.to_ratatui_lines().len(), 36);
        assert_eq!(frame.hit_at(8, 0), Some(HitTarget::Tab(0)));
        assert_eq!(frame.hit_at(500, 500), None);
    }
}
