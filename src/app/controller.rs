// src/app/controller.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Pure interactive `TUI` controller managing live/frozen models, keyboard, and mouse input.

use crossterm::event::{
    Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::Frame;
use ratatui::widgets::Paragraph;

use crate::layout::ViewId;
use crate::model::{Model, TimelineMetric};
use crate::snapshot::Snapshot;
use crate::source::SourceError;
use crate::ui::{ColorDepth, ColorScheme, HitTarget};
use crate::views::{ScreenFrame, ViewState, render_screen};

/// External side effect requested by [`App`] after handling an input event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AppAction {
    /// Keep running normally.
    #[default]
    Continue,
    /// Toggle `DCGM` profiling counter watches on the sampler thread.
    SetProfiling(bool),
    /// Exit the interactive monitor cleanly.
    Quit,
}

/// Pure terminal-independent interactive controller for `smtop`.
#[derive(Clone, Debug)]
pub struct App {
    live_model: Model,
    frozen_model: Option<Model>,
    state: ViewState,
    confirmed_profiling: bool,
    requested_profiling: bool,
    pending_profiling: usize,
    last_frame: ScreenFrame,
}

impl Default for App {
    fn default() -> Self {
        Self::new(ColorScheme::default(), ColorDepth::default())
    }
}

impl App {
    /// Creates an empty [`App`] configured with `scheme` and `depth`.
    #[must_use]
    pub fn new(scheme: ColorScheme, depth: ColorDepth) -> Self {
        Self {
            live_model: Model::new(),
            frozen_model: None,
            state: ViewState {
                scheme,
                depth,
                ..ViewState::default()
            },
            confirmed_profiling: true,
            requested_profiling: true,
            pending_profiling: 0,
            last_frame: ScreenFrame::default(),
        }
    }

    /// Returns the model currently displayed on screen (frozen while paused, live otherwise).
    #[must_use]
    pub fn displayed_model(&self) -> &Model {
        self.frozen_model.as_ref().unwrap_or(&self.live_model)
    }

    /// Returns the continuously updated live [`Model`].
    #[must_use]
    pub const fn live_model(&self) -> &Model {
        &self.live_model
    }

    /// Returns the frozen display [`Model`] snapshot when paused, if any.
    #[must_use]
    pub const fn frozen_model(&self) -> Option<&Model> {
        self.frozen_model.as_ref()
    }

    /// Returns the current [`ViewState`].
    #[must_use]
    pub const fn state(&self) -> &ViewState {
        &self.state
    }

    /// Returns a mutable reference to [`ViewState`].
    pub const fn state_mut(&mut self) -> &mut ViewState {
        &mut self.state
    }

    /// Returns the latest requested profiling state until the sampler confirms all changes.
    #[must_use]
    pub const fn profiling_enabled(&self) -> bool {
        if self.pending_profiling == 0 {
            self.confirmed_profiling
        } else {
            self.requested_profiling
        }
    }

    /// Returns the most recently rendered [`ScreenFrame`].
    #[must_use]
    pub const fn last_frame(&self) -> &ScreenFrame {
        &self.last_frame
    }

    /// Ingests a new [`Snapshot`] into [`Self::live_model`] and keeps [`ViewState::selected_gpu`] valid.
    pub fn ingest(&mut self, snapshot: Snapshot) {
        self.live_model.ingest(snapshot);
        if !self.state.paused {
            self.clamp_selected_gpu();
        }
    }

    /// Reconciles [`Self::profiling_enabled`] with the sampler thread's [`Source::set_profiling`](crate::source::Source::set_profiling) outcome.
    pub fn on_profiling_result(&mut self, requested: bool, result: &Result<(), SourceError>) {
        // The sampler replies in order, so only successful requests change the confirmed state.
        self.pending_profiling = self.pending_profiling.saturating_sub(1);
        if result.is_ok() {
            self.confirmed_profiling = requested;
        }
    }

    pub(super) const fn cancel_pending_profiling(&mut self) {
        self.pending_profiling = 0;
    }

    /// Renders a frame of `width × height` cells at `clock`, storing and returning [`Self::last_frame`].
    pub fn render(&mut self, width: u16, height: u16, clock: String) -> &ScreenFrame {
        self.state.clock = clock;
        let model = self.frozen_model.as_ref().unwrap_or(&self.live_model);
        self.last_frame =
            render_screen(model, &self.state, usize::from(width), usize::from(height));
        &self.last_frame
    }

    /// Draws the active view into a `ratatui` [`Frame`] at `clock`.
    pub fn draw(&mut self, frame: &mut Frame<'_>, clock: String) {
        let area = frame.area();
        let lines = self
            .render(area.width, area.height, clock)
            .to_ratatui_lines();
        frame.render_widget(Paragraph::new(lines), area);
    }

    /// Processes a keyboard event and returns any resulting [`AppAction`].
    pub fn handle_key(&mut self, key: KeyEvent) -> AppAction {
        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            return AppAction::Continue;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            if matches!(key.code, KeyCode::Char('c' | 'C')) {
                return AppAction::Quit;
            }
            return AppAction::Continue;
        }
        if key.modifiers.contains(KeyModifiers::ALT) {
            return AppAction::Continue;
        }

        match key.code {
            KeyCode::Char('1') => self.state.select_view(ViewId::Overview),
            KeyCode::Char('2') => self.state.select_view(ViewId::Timeline),
            KeyCode::Char('3') => self.state.select_view(ViewId::Links),
            KeyCode::Char('4') => self.state.select_view(ViewId::Processes),
            KeyCode::Down | KeyCode::Char('j') => self.step_selection(true),
            KeyCode::Up | KeyCode::Char('k') => self.step_selection(false),
            KeyCode::Enter => self.activate_selection(),
            KeyCode::Esc if !self.state.pop_view() => {
                self.state.view = ViewId::Overview;
            }
            KeyCode::Char('?') => self.state.toggle_overlay(ViewId::Why),
            KeyCode::Char('a') => self.state.toggle_overlay(ViewId::Alerts),
            KeyCode::Char('m') => {
                let has_nvlink = self.displayed_model().has_nvlink();
                self.state.cycle_metric(has_nvlink);
            }
            KeyCode::Char(' ') => self.toggle_pause(),
            KeyCode::Char('e') => self.state.toggle_media(),
            KeyCode::Char('c') => self.state.cycle_scheme(),
            KeyCode::Char('p') => {
                self.requested_profiling = !self.profiling_enabled();
                self.pending_profiling += 1;
                return AppAction::SetProfiling(self.requested_profiling);
            }
            KeyCode::Char('q') => return AppAction::Quit,
            _ => {}
        }
        AppAction::Continue
    }

    /// Processes a mouse event against [`Self::last_frame`] hit targets.
    pub fn handle_mouse(&mut self, mouse: MouseEvent) -> AppAction {
        match mouse.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some(target) = self.last_frame.hit_at(mouse.column, mouse.row) {
                    self.apply_hit_target(target);
                }
            }
            MouseEventKind::ScrollDown => self.step_selection(true),
            MouseEventKind::ScrollUp => self.step_selection(false),
            _ => {}
        }
        AppAction::Continue
    }

    /// Dispatches any `crossterm` terminal [`Event`].
    pub fn handle_terminal_event(&mut self, event: &Event) -> AppAction {
        match event {
            Event::Key(key) => self.handle_key(*key),
            Event::Mouse(mouse) => self.handle_mouse(*mouse),
            Event::Resize(_, _) | Event::FocusGained | Event::FocusLost | Event::Paste(_) => {
                AppAction::Continue
            }
        }
    }

    fn toggle_pause(&mut self) {
        if self.state.paused {
            self.state.paused = false;
            self.frozen_model = None;
            self.clamp_selected_gpu();
        } else {
            self.state.paused = true;
            self.frozen_model = Some(self.live_model.clone());
        }
    }

    fn apply_hit_target(&mut self, target: HitTarget) {
        match target {
            HitTarget::Tab(0) => self.state.select_view(ViewId::Overview),
            HitTarget::Tab(1) => self.state.select_view(ViewId::Timeline),
            HitTarget::Tab(2) => self.state.select_view(ViewId::Links),
            HitTarget::Tab(3) => self.state.select_view(ViewId::Processes),
            HitTarget::Tab(_) => {}
            HitTarget::GpuRow(gpu) => self.state.click_gpu_row(gpu),
            HitTarget::OpenGpu(gpu) => self.state.open_gpu(gpu),
            HitTarget::Alerts => self.state.push_view(ViewId::Alerts),
            HitTarget::TimelineMetric(idx) => {
                let has_nvlink = self.displayed_model().has_nvlink();
                if let Some(&metric) = TimelineMetric::ALL.get(usize::from(idx))
                    && (metric != TimelineMetric::Nvlink || has_nvlink)
                {
                    self.state.timeline_metric = metric;
                }
            }
        }
    }

    fn clamp_selected_gpu(&mut self) {
        let gpus = self.displayed_model().gpus();
        if gpus.is_empty() || gpus.iter().any(|g| g.index == self.state.selected_gpu) {
            return;
        }
        let clamped = usize::try_from(self.state.selected_gpu)
            .unwrap_or(gpus.len() - 1)
            .min(gpus.len() - 1);
        self.state.selected_gpu = gpus[clamped].index;
    }

    fn step_selection(&mut self, forward: bool) {
        if self.state.view == ViewId::Alerts {
            let count = self.displayed_model().alerts().len();
            let selected = self.state.selected_alert.min(count.saturating_sub(1));
            if count == 0 {
                self.state.selected_alert = 0;
            } else if forward {
                self.state.selected_alert = (selected + 1) % count;
            } else {
                self.state.selected_alert = (selected + count - 1) % count;
            }
            return;
        }
        self.step_gpu(forward);
    }

    fn activate_selection(&mut self) {
        if self.state.view == ViewId::Alerts {
            let alerts = self.displayed_model().alerts();
            if let Some(alert) = alerts.get(
                self.state
                    .selected_alert
                    .min(alerts.len().saturating_sub(1)),
            ) {
                let gpu_index = alert.gpu_index;
                self.state.open_gpu(gpu_index);
            }
            return;
        }
        self.state.push_view(ViewId::Detail);
    }

    fn step_gpu(&mut self, forward: bool) {
        let gpus = self.displayed_model().gpus();
        if gpus.is_empty() {
            self.state.select_next_gpu(0);
            return;
        }
        let contiguous = gpus
            .iter()
            .enumerate()
            .all(|(i, g)| usize::try_from(g.index) == Ok(i));
        if contiguous {
            if forward {
                self.state.select_next_gpu(gpus.len());
            } else {
                self.state.select_prev_gpu(gpus.len());
            }
        } else {
            let cur = gpus
                .iter()
                .position(|g| g.index == self.state.selected_gpu)
                .unwrap_or(0);
            let next = if forward {
                (cur + 1) % gpus.len()
            } else {
                (cur + gpus.len() - 1) % gpus.len()
            };
            self.state.selected_gpu = gpus[next].index;
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::time::{Duration, SystemTime};

    use crossterm::event::{
        KeyCode, KeyEventKind, KeyEventState, KeyModifiers, MouseButton, MouseEventKind,
    };
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::*;
    use crate::cli::Scenario;
    use crate::layout::ViewId;
    use crate::model::TimelineMetric;
    use crate::snapshot::{DcgmStatus, GpuSample, Health, Reading};
    use crate::source::Source;
    use crate::source::demo::{DemoConfig, DemoSource};
    use crate::ui::HitTarget;

    fn key_press(code: KeyCode) -> KeyEvent {
        KeyEvent {
            code,
            modifiers: KeyModifiers::NONE,
            kind: KeyEventKind::Press,
            state: KeyEventState::NONE,
        }
    }

    fn key_with_mod(code: KeyCode, modifiers: KeyModifiers, kind: KeyEventKind) -> KeyEvent {
        KeyEvent {
            code,
            modifiers,
            kind,
            state: KeyEventState::NONE,
        }
    }

    fn mouse_ev(kind: MouseEventKind, column: u16, row: u16) -> MouseEvent {
        MouseEvent {
            kind,
            column,
            row,
            modifiers: KeyModifiers::NONE,
        }
    }

    fn warmed_app(scenario: Scenario, gpus: u8, ticks: usize) -> (App, DemoSource) {
        let mut demo = DemoSource::new(DemoConfig {
            scenario,
            gpus,
            mig: false,
        });
        let mut app = App::default();
        for _ in 0..ticks {
            app.ingest(demo.sample().unwrap());
        }
        (app, demo)
    }

    fn find_target(frame: &ScreenFrame, target: HitTarget) -> Option<(u16, u16)> {
        for (r, line) in frame.lines.iter().enumerate() {
            let width = line.cell_width();
            for c in 0..width {
                if line.hit_at(c) == Some(target) {
                    return Some((u16::try_from(c).unwrap(), u16::try_from(r).unwrap()));
                }
            }
        }
        None
    }

    fn buffer_row_text(term: &Terminal<TestBackend>, row: u16) -> String {
        let buf = term.backend().buffer();
        let width = buf.area.width;
        let mut out = String::with_capacity(usize::from(width));
        for col in 0..width {
            out.push_str(buf[(col, row)].symbol());
        }
        out
    }

    #[test]
    fn keyboard_navigation_and_view_stack() {
        let (mut app, _) = warmed_app(Scenario::Train, 4, 20);
        assert_eq!(app.state().view, ViewId::Overview);

        // Release events and non-quit Ctrl/Alt chords are ignored.
        assert_eq!(
            app.handle_key(key_with_mod(
                KeyCode::Char('q'),
                KeyModifiers::NONE,
                KeyEventKind::Release
            )),
            AppAction::Continue
        );
        assert_eq!(
            app.handle_key(key_with_mod(
                KeyCode::Char('2'),
                KeyModifiers::ALT,
                KeyEventKind::Press
            )),
            AppAction::Continue
        );
        assert_eq!(
            app.handle_key(key_with_mod(
                KeyCode::Char('x'),
                KeyModifiers::CONTROL,
                KeyEventKind::Press
            )),
            AppAction::Continue
        );
        assert_eq!(app.state().view, ViewId::Overview);

        // 1..=4 switch top-level views directly.
        app.handle_key(key_press(KeyCode::Char('2')));
        assert_eq!(app.state().view, ViewId::Timeline);
        app.handle_key(key_press(KeyCode::Char('3')));
        assert_eq!(app.state().view, ViewId::Links);
        app.handle_key(key_press(KeyCode::Char('4')));
        assert_eq!(app.state().view, ViewId::Processes);
        app.handle_key(key_press(KeyCode::Char('1')));
        assert_eq!(app.state().view, ViewId::Overview);

        // GPU selection via j/k and Down/Up (including KeyEventKind::Repeat).
        app.handle_key(key_press(KeyCode::Char('j')));
        assert_eq!(app.state().selected_gpu, 1);
        app.handle_key(key_with_mod(
            KeyCode::Down,
            KeyModifiers::NONE,
            KeyEventKind::Repeat,
        ));
        assert_eq!(app.state().selected_gpu, 2);
        app.handle_key(key_press(KeyCode::Char('k')));
        assert_eq!(app.state().selected_gpu, 1);
        app.handle_key(key_press(KeyCode::Up));
        assert_eq!(app.state().selected_gpu, 0);
        app.handle_key(key_press(KeyCode::Up));
        assert_eq!(app.state().selected_gpu, 3);

        // View stack: Timeline -> Enter (Detail) -> ? (Why) -> ? (Detail) -> a (Alerts) -> a (Detail) -> Esc -> Esc.
        app.handle_key(key_press(KeyCode::Char('2')));
        app.handle_key(key_press(KeyCode::Enter));
        assert_eq!(app.state().view, ViewId::Detail);
        app.handle_key(key_with_mod(
            KeyCode::Char('?'),
            KeyModifiers::SHIFT,
            KeyEventKind::Press,
        ));
        assert_eq!(app.state().view, ViewId::Why);
        app.handle_key(key_press(KeyCode::Char('?')));
        assert_eq!(app.state().view, ViewId::Detail);
        app.handle_key(key_press(KeyCode::Char('a')));
        assert_eq!(app.state().view, ViewId::Alerts);
        app.handle_key(key_press(KeyCode::Char('a')));
        assert_eq!(app.state().view, ViewId::Detail);
        app.handle_key(key_press(KeyCode::Esc));
        assert_eq!(app.state().view, ViewId::Timeline);
        app.handle_key(key_press(KeyCode::Esc));
        assert_eq!(app.state().view, ViewId::Overview);
    }

    #[test]
    fn keyboard_metrics_colors_profiling_and_quit() {
        let (mut app, _) = warmed_app(Scenario::Train, 4, 20);
        assert_eq!(app.state().scheme, ColorScheme::Metric);
        assert!(app.profiling_enabled());

        assert_eq!(app.state().timeline_metric, TimelineMetric::SmActive);
        app.handle_key(key_press(KeyCode::Char('m')));
        assert_eq!(app.state().timeline_metric, TimelineMetric::Tensor);
        app.handle_key(key_press(KeyCode::Char('m')));
        assert_eq!(app.state().timeline_metric, TimelineMetric::Hbm);
        app.handle_key(key_press(KeyCode::Char('m')));
        assert_eq!(app.state().timeline_metric, TimelineMetric::Nvlink);
        app.handle_key(key_press(KeyCode::Char('m')));
        assert_eq!(app.state().timeline_metric, TimelineMetric::Power);

        app.handle_key(key_press(KeyCode::Char('c')));
        assert_eq!(app.state().scheme, ColorScheme::Heat);
        app.handle_key(key_press(KeyCode::Char('c')));
        assert_eq!(app.state().scheme, ColorScheme::State);
        app.handle_key(key_press(KeyCode::Char('c')));
        assert_eq!(app.state().scheme, ColorScheme::Metric);

        assert_eq!(
            app.handle_key(key_press(KeyCode::Char('p'))),
            AppAction::SetProfiling(false)
        );
        assert!(!app.profiling_enabled());
        app.on_profiling_result(false, &Ok(()));
        assert!(!app.profiling_enabled());

        assert_eq!(
            app.handle_key(key_press(KeyCode::Char('p'))),
            AppAction::SetProfiling(true)
        );
        assert!(app.profiling_enabled());
        app.on_profiling_result(true, &Err(SourceError::HostEngineLost));
        assert!(!app.profiling_enabled());

        assert_eq!(
            app.handle_key(key_press(KeyCode::Char('q'))),
            AppAction::Quit
        );
        assert_eq!(
            app.handle_key(key_with_mod(
                KeyCode::Char('c'),
                KeyModifiers::CONTROL,
                KeyEventKind::Press
            )),
            AppAction::Quit
        );
        assert_eq!(
            app.handle_key(key_with_mod(
                KeyCode::Char('C'),
                KeyModifiers::CONTROL | KeyModifiers::SHIFT,
                KeyEventKind::Press
            )),
            AppAction::Quit
        );
        assert_eq!(app.state().scheme, ColorScheme::Metric);
    }

    #[test]
    fn overlapping_profiling_requests_reconcile_to_the_last_success() {
        let toggle = key_press(KeyCode::Char('p'));
        let ok = Ok(());
        let err = Err(SourceError::HostEngineLost);
        for (release, enable, expected) in [
            (&err, &err, true),
            (&ok, &err, false),
            (&err, &ok, true),
            (&ok, &ok, true),
        ] {
            let mut app = App::default();
            assert_eq!(app.handle_key(toggle), AppAction::SetProfiling(false));
            assert_eq!(app.handle_key(toggle), AppAction::SetProfiling(true));
            app.on_profiling_result(false, release);
            assert!(app.profiling_enabled());
            app.on_profiling_result(true, enable);
            assert_eq!(app.profiling_enabled(), expected);
            assert_eq!(app.handle_key(toggle), AppAction::SetProfiling(!expected));
        }
    }

    #[test]
    fn pause_freezes_displayed_model_while_live_sampling_continues_and_draws_via_test_backend() {
        let (mut app, mut demo) = warmed_app(Scenario::Train, 8, 12);
        let mut terminal = Terminal::new(TestBackend::new(140, 36)).unwrap();

        app.handle_key(key_press(KeyCode::Char(' ')));
        assert!(app.state().paused);
        assert!(app.frozen_model().is_some());
        assert_eq!(app.displayed_model().tick_count(), 12);

        for _ in 0..5 {
            app.ingest(demo.sample().unwrap());
        }
        assert_eq!(app.live_model().tick_count(), 17);
        assert_eq!(app.displayed_model().tick_count(), 12);

        terminal
            .draw(|frame| app.draw(frame, "14:22:05".to_owned()))
            .unwrap();
        let header = buffer_row_text(&terminal, 0);
        assert!(header.contains("paused"), "header={header:?}");
        assert!(header.contains("14:22:05"), "header={header:?}");
        for row in 0..36_u16 {
            assert_eq!(
                buffer_row_text(&terminal, row).chars().count(),
                app.last_frame().lines[usize::from(row)]
                    .plain_text()
                    .chars()
                    .count()
            );
        }

        // Unpausing drops frozen_model and jumps immediately to tick 17.
        app.handle_key(key_press(KeyCode::Char(' ')));
        assert!(!app.state().paused);
        assert!(app.frozen_model().is_none());
        assert_eq!(app.displayed_model().tick_count(), 17);
    }

    #[test]
    fn mouse_clicks_and_scroll_drive_tabs_gpu_rows_alerts_and_timeline_metrics() {
        let (mut app, _) = warmed_app(Scenario::Train, 8, 65);
        app.render(140, 36, "12:00:00".to_owned());

        // Click Tabs 1..=3 and back to 0.
        for (tab_idx, expected_view) in [
            (1_u8, ViewId::Timeline),
            (2, ViewId::Links),
            (3, ViewId::Processes),
            (0, ViewId::Overview),
        ] {
            let (col, row) =
                find_target(app.last_frame(), HitTarget::Tab(tab_idx)).expect("tab hit target");
            app.handle_terminal_event(&Event::Mouse(mouse_ev(
                MouseEventKind::Down(MouseButton::Left),
                col,
                row,
            )));
            assert_eq!(app.state().view, expected_view);
            app.render(140, 36, "12:00:00".to_owned());
        }

        // Click GPU 3 row once to select, twice to drill into Detail.
        let (g3_col, g3_row) =
            find_target(app.last_frame(), HitTarget::GpuRow(3)).expect("GPU 3 row target");
        app.handle_mouse(mouse_ev(
            MouseEventKind::Down(MouseButton::Left),
            g3_col,
            g3_row,
        ));
        assert_eq!(app.state().selected_gpu, 3);
        assert_eq!(app.state().view, ViewId::Overview);
        app.handle_mouse(mouse_ev(
            MouseEventKind::Down(MouseButton::Left),
            g3_col,
            g3_row,
        ));
        assert_eq!(app.state().view, ViewId::Detail);

        // Return to Overview at narrower width so "+N more" (HitTarget::Alerts) appears in alert strip.
        app.handle_key(key_press(KeyCode::Char('1')));
        app.render(45, 24, "12:00:00".to_owned());
        let (alert_more_col, alert_more_row) =
            find_target(app.last_frame(), HitTarget::Alerts).expect("+N more alerts target");
        app.handle_mouse(mouse_ev(
            MouseEventKind::Down(MouseButton::Left),
            alert_more_col,
            alert_more_row,
        ));
        assert_eq!(app.state().view, ViewId::Alerts);
        app.render(120, 30, "12:00:00".to_owned());

        // Click an alert entry (OpenGpu(7)) inside Alerts view to jump straight to GPU 7 Detail.
        let (open7_col, open7_row) =
            find_target(app.last_frame(), HitTarget::OpenGpu(7)).expect("OpenGpu(7) alert target");
        app.handle_mouse(mouse_ev(
            MouseEventKind::Down(MouseButton::Left),
            open7_col,
            open7_row,
        ));
        assert_eq!(app.state().view, ViewId::Detail);
        assert_eq!(app.state().selected_gpu, 7);

        // Mouse scroll wheel moves selection up/down.
        app.handle_mouse(mouse_ev(MouseEventKind::ScrollDown, 0, 0));
        assert_eq!(app.state().selected_gpu, 0);
        app.handle_mouse(mouse_ev(MouseEventKind::ScrollUp, 0, 0));
        assert_eq!(app.state().selected_gpu, 7);

        // Timeline metric clicks on 8-GPU node (indices 0..=4 including NVLink = 3).
        app.handle_key(key_press(KeyCode::Char('2')));
        app.render(140, 36, "12:00:00".to_owned());
        for (idx, metric) in TimelineMetric::ALL.iter().copied().enumerate() {
            let target = HitTarget::TimelineMetric(u8::try_from(idx).unwrap());
            let (mc, mr) = find_target(app.last_frame(), target).expect("timeline metric target");
            app.handle_mouse(mouse_ev(MouseEventKind::Down(MouseButton::Left), mc, mr));
            assert_eq!(app.state().timeline_metric, metric);
            app.render(140, 36, "12:00:00".to_owned());
        }

        // Timeline metric click on 1-GPU node (no NVLink): Power still carries index 4 and maps to Power!
        let (mut single_gpu_app, _) = warmed_app(Scenario::Train, 1, 15);
        single_gpu_app.handle_key(key_press(KeyCode::Char('2')));
        single_gpu_app.render(140, 36, "12:00:00".to_owned());
        assert!(find_target(single_gpu_app.last_frame(), HitTarget::TimelineMetric(3)).is_none());
        let (pwr_col, pwr_row) =
            find_target(single_gpu_app.last_frame(), HitTarget::TimelineMetric(4))
                .expect("1-GPU Power timeline metric target");
        single_gpu_app.handle_mouse(mouse_ev(
            MouseEventKind::Down(MouseButton::Left),
            pwr_col,
            pwr_row,
        ));
        assert_eq!(
            single_gpu_app.state().timeline_metric,
            TimelineMetric::Power
        );

        // Non-left clicks, empty-space clicks, and Resize events are safe no-ops.
        assert_eq!(
            single_gpu_app.handle_mouse(mouse_ev(MouseEventKind::Down(MouseButton::Right), 0, 0)),
            AppAction::Continue
        );
        assert_eq!(
            single_gpu_app.handle_mouse(mouse_ev(MouseEventKind::Down(MouseButton::Left), 139, 35)),
            AppAction::Continue
        );
        assert_eq!(
            single_gpu_app.handle_terminal_event(&Event::Resize(100, 30)),
            AppAction::Continue
        );
    }

    #[test]
    fn sparse_and_empty_gpu_snapshots_initialize_clamp_and_step_cleanly() {
        let mut app = App::new(ColorScheme::Heat, ColorDepth::Ansi256);
        app.state_mut().selected_gpu = 0;
        // Empty GPU snapshot: stepping does not panic.
        app.handle_key(key_press(KeyCode::Down));
        assert_eq!(app.state().selected_gpu, 0);

        // Sparse DCGM GPU indices [2, 5]: ingest initializes selected_gpu from 0 -> 2.
        app.ingest(Snapshot {
            taken_at: SystemTime::UNIX_EPOCH + Duration::from_secs(1),
            dcgm: DcgmStatus::Connected,
            gpus: vec![
                GpuSample {
                    index: 2,
                    uuid: "GPU-2".into(),
                    fb_total_bytes: Reading::Value(80 << 30),
                    ..GpuSample::default()
                },
                GpuSample {
                    index: 5,
                    uuid: "GPU-5".into(),
                    fb_total_bytes: Reading::Value(80 << 30),
                    ..GpuSample::default()
                },
            ],
            ..Snapshot::default()
        });
        assert_eq!(app.state().selected_gpu, 2);
        app.handle_key(key_press(KeyCode::Down));
        assert_eq!(app.state().selected_gpu, 5);
        app.handle_key(key_press(KeyCode::Down));
        assert_eq!(app.state().selected_gpu, 2);
        app.handle_key(key_press(KeyCode::Up));
        assert_eq!(app.state().selected_gpu, 5);
    }

    #[test]
    fn alerts_view_steps_selected_alert_and_opens_its_gpu_on_enter() {
        let marker_row = |app: &mut App| {
            app.render(120, 30, String::new())
                .lines
                .iter()
                .position(|line| line.plain_text().contains("▸▲"))
                .unwrap()
        };
        let (mut app, _) = warmed_app(Scenario::Train, 8, 70);
        assert!(!app.displayed_model().alerts().is_empty());
        let first_gpu = app.displayed_model().alerts()[0].gpu_index;
        let second_gpu = app.displayed_model().alerts()[1].gpu_index;

        app.state_mut().selected_gpu = 0;
        app.handle_key(key_press(KeyCode::Char('a')));
        assert_eq!(app.state().view, ViewId::Alerts);
        assert_eq!(app.state().selected_alert, 0);
        let first_row = marker_row(&mut app);

        app.handle_key(key_press(KeyCode::Down));
        assert_eq!(app.state().selected_alert, 1);
        assert!(marker_row(&mut app) > first_row);
        app.handle_key(key_press(KeyCode::Enter));
        assert_eq!(app.state().view, ViewId::Detail);
        assert_eq!(app.state().selected_gpu, second_gpu);

        app.handle_key(key_press(KeyCode::Char('a')));
        app.handle_key(key_press(KeyCode::Up));
        assert_eq!(app.state().selected_alert, 0);
        app.handle_key(key_press(KeyCode::Enter));
        assert_eq!(app.state().view, ViewId::Detail);
        assert_eq!(app.state().selected_gpu, first_gpu);
    }

    #[test]
    fn wrapped_alerts_keep_the_selection_visible_and_clickable() {
        let mut app = App::default();
        app.ingest(Snapshot {
            gpus: (0..8)
                .map(|index| GpuSample {
                    index,
                    uuid: format!("GPU-{index}"),
                    fb_total_bytes: Reading::Value(100 << 30),
                    fb_used_bytes: Reading::Value(99 << 30),
                    health: Health {
                        ecc_dbe_total: Reading::Value(1),
                        row_remap_failure: Reading::Value(true),
                        ..Health::default()
                    },
                    ..GpuSample::default()
                })
                .collect(),
            ..Snapshot::default()
        });
        assert_eq!(app.displayed_model().alerts().len(), 24);
        app.handle_key(key_press(KeyCode::Char('a')));
        app.handle_key(key_press(KeyCode::Up));
        assert_eq!(app.state().selected_alert, 23);
        for (w, h) in [(80, 24), (60, 19), (40, 10)] {
            let frame = app.render(w, h, String::new());
            let selected = frame
                .lines
                .iter()
                .find(|line| line.plain_text().contains("▸▲ GPU 7: HBM"))
                .unwrap();
            assert_eq!(selected.hit_at(4), Some(HitTarget::OpenGpu(7)));
        }
        app.handle_key(key_press(KeyCode::Enter));
        assert_eq!(app.state().view, ViewId::Detail);
        assert_eq!(app.state().selected_gpu, 7);
        app.handle_key(key_press(KeyCode::Char('a')));
        // A retained alert may expire between frames, leaving a stale selection.
        app.state_mut().selected_alert = 99;
        app.handle_mouse(mouse_ev(MouseEventKind::ScrollUp, 0, 0));
        let frame = app.render(40, 10, String::new());
        let row = frame
            .lines
            .iter()
            .position(|line| line.plain_text().contains("▸▲ GPU 7: 1 uncorrectable"))
            .unwrap();
        assert!(frame.lines[row + 1].plain_text().contains("recorded."));
        app.state_mut().selected_gpu = 0;
        app.handle_mouse(mouse_ev(
            MouseEventKind::Down(MouseButton::Left),
            4,
            u16::try_from(row + 1).unwrap(),
        ));
        assert_eq!(app.state().view, ViewId::Detail);
        assert_eq!(app.state().selected_gpu, 7);
    }

    #[test]
    fn media_hotkey_toggles_encoder_decoder_visibility() {
        let mut app = App::default();
        assert!(!app.state().show_media);
        assert_eq!(
            app.handle_key(key_press(KeyCode::Char('e'))),
            AppAction::Continue
        );
        assert!(app.state().show_media);
        assert_eq!(
            app.handle_key(key_press(KeyCode::Char('e'))),
            AppAction::Continue
        );
        assert!(!app.state().show_media);
    }
}
