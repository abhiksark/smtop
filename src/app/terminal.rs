// src/app/terminal.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Event-loop driver, terminal raw-mode/alternate-screen `RAII` guard, signals, and panic restore.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::time::Duration;

use crossterm::event::Event;
use ratatui::Terminal;
use ratatui::backend::{Backend, CrosstermBackend};

use crate::app::clock;
use crate::app::controller::{App, AppAction};
use crate::app::sampler::{Sampler, SamplerEvent};
use crate::source::Source;

/// Default input poll timeout (`25 ms`) keeping `UI` and signal response well under `50 ms`.
pub const POLL_TIMEOUT: Duration = Duration::from_millis(25);

/// Source of terminal input events (`Key`, `Mouse`, `Resize`), abstracted for headless testing.
pub trait EventSource {
    /// Waits up to `timeout` for an event to become ready.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if polling the input stream fails.
    fn poll(&mut self, timeout: Duration) -> io::Result<bool>;

    /// Reads the next ready terminal [`Event`].
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if reading the input stream fails.
    fn read(&mut self) -> io::Result<Event>;
}

/// Hardware `crossterm` event reader backed by the controlling `TTY`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CrosstermEvents;

impl EventSource for CrosstermEvents {
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn poll(&mut self, timeout: Duration) -> io::Result<bool> {
        crossterm::event::poll(timeout)
    }

    #[cfg_attr(coverage_nightly, coverage(off))]
    fn read(&mut self) -> io::Result<Event> {
        crossterm::event::read()
    }
}

/// Atomic gate ensuring terminal restoration executes at most once across panic and [`Drop`].
#[derive(Debug, Default)]
pub(crate) struct PanicCleanupGate {
    armed: AtomicBool,
}

impl PanicCleanupGate {
    pub(crate) const fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
        }
    }

    pub(crate) fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }

    pub(crate) fn restore_once(&self, restore: impl FnOnce()) {
        if self.armed.swap(false, Ordering::SeqCst) {
            restore();
        }
    }
}

/// Converts a `ratatui` [`Backend::Error`] into an [`io::Error`] without wrapping [`io::Error`].
pub trait IntoIoError {
    /// Converts `self` into an [`io::Error`].
    fn into_io_error(self) -> io::Error;
}

impl IntoIoError for io::Error {
    fn into_io_error(self) -> io::Error {
        self
    }
}

impl IntoIoError for std::convert::Infallible {
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn into_io_error(self) -> io::Error {
        match self {}
    }
}

/// Runs the interactive `smtop` loop over any `ratatui` [`Backend`] and [`EventSource`].
///
/// # Errors
///
/// Returns an [`io::Error`] when drawing to `terminal` or reading `events` fails with a
/// non-[`Interrupted`](io::ErrorKind::Interrupted) error.
pub fn run_event_loop<B, E, C>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    sampler: &mut Sampler,
    events: &mut E,
    shutdown: &AtomicBool,
    clock_fn: &mut C,
    poll_timeout: Duration,
) -> io::Result<()>
where
    B: Backend,
    B::Error: IntoIoError,
    E: EventSource,
    C: FnMut() -> String,
{
    let mut dirty = true;
    let mut last_clock = String::new();

    loop {
        while let Some(ev) = sampler.try_recv() {
            match ev {
                SamplerEvent::Snapshot(snap) => app.ingest(*snap),
                SamplerEvent::ProfilingResult { requested, result } => {
                    app.on_profiling_result(requested, &result);
                }
            }
            dirty = true;
        }

        if shutdown.load(Ordering::Relaxed) {
            sampler.shutdown();
            return Ok(());
        }

        let now_clock = clock_fn();
        if now_clock != last_clock {
            dirty = true;
        }

        if dirty {
            last_clock.clone_from(&now_clock);
            if let Err(e) = terminal.draw(|frame| app.draw(frame, now_clock.clone())) {
                sampler.shutdown();
                return Err(e.into_io_error());
            }
            dirty = false;
        }

        let has_event = match events.poll(poll_timeout) {
            Ok(ready) => ready,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                sampler.shutdown();
                return Err(e);
            }
        };
        if !has_event {
            continue;
        }

        match drain_input_batch(app, sampler, events, shutdown, &mut dirty) {
            Ok(true) => {
                sampler.shutdown();
                return Ok(());
            }
            Ok(false) => {}
            Err(e) => {
                sampler.shutdown();
                return Err(e);
            }
        }
    }
}

fn drain_input_batch<E: EventSource>(
    app: &mut App,
    sampler: &Sampler,
    events: &mut E,
    shutdown: &AtomicBool,
    dirty: &mut bool,
) -> io::Result<bool> {
    loop {
        let ev = match events.read() {
            Ok(ev) => ev,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => return Ok(false),
            Err(e) => return Err(e),
        };
        *dirty = true;
        match app.handle_terminal_event(&ev) {
            AppAction::Continue => {}
            AppAction::SetProfiling(on) => {
                if !sampler.set_profiling(on) {
                    app.cancel_pending_profiling();
                }
            }
            AppAction::Quit => return Ok(true),
        }
        if shutdown.load(Ordering::Relaxed) {
            return Ok(true);
        }
        match events.poll(Duration::ZERO) {
            Ok(true) => {}
            Ok(false) => return Ok(false),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => return Ok(false),
            Err(e) => return Err(e),
        }
    }
}

static TTY_CLEANUP_GATE: PanicCleanupGate = PanicCleanupGate::new();
static PANIC_HOOK_INIT: Once = Once::new();

#[cfg_attr(coverage_nightly, coverage(off))]
fn restore_crossterm_tty() {
    let _ = crossterm::execute!(
        io::stdout(),
        crossterm::cursor::Show,
        crossterm::event::DisableMouseCapture,
        crossterm::terminal::LeaveAlternateScreen,
    );
    let _ = crossterm::terminal::disable_raw_mode();
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn install_panic_hook_once() {
    PANIC_HOOK_INIT.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            TTY_CLEANUP_GATE.restore_once(restore_crossterm_tty);
            prev(info);
        }));
    });
}

struct TerminalGuard;

impl TerminalGuard {
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn enter() -> io::Result<Self> {
        install_panic_hook_once();
        crossterm::terminal::enable_raw_mode()?;
        if let Err(e) = crossterm::execute!(
            io::stdout(),
            crossterm::terminal::EnterAlternateScreen,
            crossterm::event::EnableMouseCapture,
            crossterm::cursor::Hide,
        ) {
            let _ = crossterm::terminal::disable_raw_mode();
            return Err(e);
        }
        TTY_CLEANUP_GATE.arm();
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn drop(&mut self) {
        TTY_CLEANUP_GATE.restore_once(restore_crossterm_tty);
    }
}

struct SignalGuard {
    ids: Vec<signal_hook::SigId>,
}

impl SignalGuard {
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn register(shutdown: &Arc<AtomicBool>) -> io::Result<Self> {
        let mut guard = Self {
            ids: Vec::with_capacity(3),
        };
        for sig in [
            signal_hook::consts::SIGINT,
            signal_hook::consts::SIGTERM,
            signal_hook::consts::SIGHUP,
        ] {
            let id = signal_hook::flag::register(sig, Arc::clone(shutdown))?;
            guard.ids.push(id);
        }
        Ok(guard)
    }
}

impl Drop for SignalGuard {
    #[cfg_attr(coverage_nightly, coverage(off))]
    fn drop(&mut self) {
        for id in self.ids.drain(..) {
            signal_hook::low_level::unregister(id);
        }
    }
}

/// Enters raw mode, alternate screen, mouse capture, and signal/panic guards on `stdout`,
/// spawns [`Sampler`], and drives [`run_event_loop`] until exit.
///
/// # Errors
///
/// Returns an [`io::Error`] if `TTY` setup, signal registration, or terminal rendering fails.
#[cfg_attr(coverage_nightly, coverage(off))]
pub fn run_crossterm_session(
    mut app: App,
    source: Box<dyn Source>,
    interval: Duration,
) -> io::Result<()> {
    let shutdown = Arc::new(AtomicBool::new(false));
    let _signals = SignalGuard::register(&shutdown)?;
    let _tty_guard = TerminalGuard::enter()?;
    let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    let mut sampler = Sampler::spawn(source, interval);
    let mut events = CrosstermEvents;
    let mut clock_fn = clock::format_now;
    let result = run_event_loop(
        &mut terminal,
        &mut app,
        &mut sampler,
        &mut events,
        &shutdown,
        &mut clock_fn,
        POLL_TIMEOUT,
    );
    sampler.shutdown();
    let _ = terminal.show_cursor();
    result
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyEventState, KeyModifiers};
    use ratatui::backend::TestBackend;

    use super::*;
    use crate::cli::Scenario;
    use crate::layout::ViewId;
    use crate::snapshot::DcgmStatus;
    use crate::source::Source;
    use crate::source::demo::{DemoConfig, DemoSource};

    enum ScriptStep {
        PollIdle,
        PollInterruptedAndSignal(Arc<AtomicBool>),
        Event(Event),
        ReadInterrupted,
        PollError(io::ErrorKind),
        ReadError(io::ErrorKind),
    }

    struct ScriptedEvents {
        steps: VecDeque<ScriptStep>,
        pending_read: Option<io::Result<Event>>,
    }

    impl ScriptedEvents {
        fn new(steps: impl IntoIterator<Item = ScriptStep>) -> Self {
            Self {
                steps: steps.into_iter().collect(),
                pending_read: None,
            }
        }
    }

    impl EventSource for ScriptedEvents {
        fn poll(&mut self, _timeout: Duration) -> io::Result<bool> {
            if self.pending_read.is_some() {
                return Ok(true);
            }
            match self.steps.pop_front() {
                Some(ScriptStep::PollIdle) | None => Ok(false),
                Some(ScriptStep::PollInterruptedAndSignal(flag)) => {
                    flag.store(true, Ordering::SeqCst);
                    Err(io::ErrorKind::Interrupted.into())
                }
                Some(ScriptStep::Event(ev)) => {
                    self.pending_read = Some(Ok(ev));
                    Ok(true)
                }
                Some(ScriptStep::ReadInterrupted) => {
                    self.pending_read = Some(Err(io::ErrorKind::Interrupted.into()));
                    Ok(true)
                }
                Some(ScriptStep::PollError(kind)) => Err(kind.into()),
                Some(ScriptStep::ReadError(kind)) => {
                    self.pending_read = Some(Err(kind.into()));
                    Ok(true)
                }
            }
        }

        fn read(&mut self) -> io::Result<Event> {
            self.pending_read
                .take()
                .unwrap_or_else(|| Err(io::ErrorKind::UnexpectedEof.into()))
        }
    }

    fn key(ch: char) -> Event {
        Event::Key(KeyEvent {
            code: KeyCode::Char(ch),
            modifiers: KeyModifiers::NONE,
            kind: KeyEventKind::Press,
            state: KeyEventState::NONE,
        })
    }

    fn demo_sampler(gpus: u8) -> Sampler {
        let mut demo = DemoSource::new(DemoConfig {
            scenario: Scenario::Train,
            gpus,
            mig: false,
        });
        let _ = demo.sample();
        Sampler::spawn(Box::new(demo), Duration::from_millis(20))
    }

    #[test]
    fn unsent_profiling_toggle_keeps_the_confirmed_state() {
        let mut app = App::default();
        let mut sampler = demo_sampler(1);
        sampler.shutdown();
        let mut events = ScriptedEvents::new([ScriptStep::Event(key('p'))]);
        assert!(events.poll(Duration::ZERO).unwrap());
        let mut dirty = false;
        drain_input_batch(
            &mut app,
            &sampler,
            &mut events,
            &AtomicBool::new(false),
            &mut dirty,
        )
        .unwrap();
        assert!(app.profiling_enabled());
    }

    #[test]
    fn event_loop_drains_sampler_handles_keys_toggles_profiling_resizes_and_quits_on_q() {
        let mut terminal = Terminal::new(TestBackend::new(120, 32)).unwrap();
        let mut app = App::default();
        let mut sampler = demo_sampler(4);
        // Wait briefly so the initial sampler snapshot is queued before frame 1.
        std::thread::sleep(Duration::from_millis(15));

        let shutdown = AtomicBool::new(false);
        let mut events = ScriptedEvents::new([
            ScriptStep::Event(key('2')),
            ScriptStep::Event(key('p')),
            ScriptStep::PollIdle,
            ScriptStep::Event(Event::Resize(100, 28)),
            ScriptStep::ReadInterrupted,
            ScriptStep::Event(key('q')),
        ]);
        let mut ticks = 0_u32;
        let mut clock_fn = || {
            ticks += 1;
            format!("10:00:{:02}", ticks.min(59))
        };

        run_event_loop(
            &mut terminal,
            &mut app,
            &mut sampler,
            &mut events,
            &shutdown,
            &mut clock_fn,
            Duration::from_millis(5),
        )
        .expect("event loop should exit cleanly on q");

        assert_eq!(app.state().view, ViewId::Timeline);
        assert!(!app.profiling_enabled());
        assert!(app.live_model().tick_count() >= 1);
        // Confirm ProfilingReleased snapshot or command was processed cleanly and sampler stopped.
        assert!(!sampler.set_profiling(true));
    }

    #[test]
    fn event_loop_exits_cleanly_on_signal_interrupting_poll() {
        let mut terminal = Terminal::new(TestBackend::new(100, 24)).unwrap();
        let mut app = App::default();
        let mut sampler = demo_sampler(2);
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut events = ScriptedEvents::new([
            ScriptStep::PollIdle,
            ScriptStep::PollInterruptedAndSignal(Arc::clone(&shutdown)),
        ]);
        let mut clock_fn = || "12:00:00".to_owned();

        run_event_loop(
            &mut terminal,
            &mut app,
            &mut sampler,
            &mut events,
            &shutdown,
            &mut clock_fn,
            Duration::from_millis(5),
        )
        .expect("SIGTERM/SIGINT interrupting poll with EINTR must exit 0 cleanly");
        assert!(!sampler.set_profiling(false));

        // Also check pre-set signal before entering poll.
        let mut sampler2 = demo_sampler(1);
        let already_signaled = AtomicBool::new(true);
        let mut idle_events = ScriptedEvents::new([]);
        run_event_loop(
            &mut terminal,
            &mut app,
            &mut sampler2,
            &mut idle_events,
            &already_signaled,
            &mut clock_fn,
            Duration::from_millis(5),
        )
        .expect("pre-signaled shutdown exits immediately");
        assert!(!sampler2.set_profiling(false));
    }

    #[test]
    fn event_loop_propagates_genuine_poll_and_read_io_errors_and_stops_sampler() {
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        let mut app = App::default();
        let shutdown = AtomicBool::new(false);
        let mut clock_fn = || "12:00:00".to_owned();

        let mut sampler1 = demo_sampler(1);
        let mut poll_err_events =
            ScriptedEvents::new([ScriptStep::PollError(io::ErrorKind::BrokenPipe)]);
        let err1 = run_event_loop(
            &mut terminal,
            &mut app,
            &mut sampler1,
            &mut poll_err_events,
            &shutdown,
            &mut clock_fn,
            Duration::from_millis(5),
        )
        .unwrap_err();
        assert_eq!(err1.kind(), io::ErrorKind::BrokenPipe);
        assert!(!sampler1.set_profiling(false));

        let mut sampler2 = demo_sampler(1);
        let mut read_err_events =
            ScriptedEvents::new([ScriptStep::ReadError(io::ErrorKind::ConnectionReset)]);
        let err2 = run_event_loop(
            &mut terminal,
            &mut app,
            &mut sampler2,
            &mut read_err_events,
            &shutdown,
            &mut clock_fn,
            Duration::from_millis(5),
        )
        .unwrap_err();
        assert_eq!(err2.kind(), io::ErrorKind::ConnectionReset);
        assert!(!sampler2.set_profiling(false));
    }

    #[test]
    fn event_loop_propagates_draw_and_mid_batch_poll_errors_cleanly() {
        use ratatui::backend::{ClearType, WindowSize};
        use ratatui::buffer::Cell;
        use ratatui::layout::{Position, Size};

        struct FailingDrawBackend;

        impl Backend for FailingDrawBackend {
            type Error = io::Error;

            fn draw<'a, I>(&mut self, _content: I) -> io::Result<()>
            where
                I: Iterator<Item = (u16, u16, &'a Cell)>,
            {
                Err(io::ErrorKind::StorageFull.into())
            }
            fn hide_cursor(&mut self) -> io::Result<()> {
                Ok(())
            }
            fn show_cursor(&mut self) -> io::Result<()> {
                Ok(())
            }
            fn get_cursor_position(&mut self) -> io::Result<Position> {
                Ok(Position::new(0, 0))
            }
            fn set_cursor_position<P: Into<Position>>(&mut self, _pos: P) -> io::Result<()> {
                Ok(())
            }
            fn clear(&mut self) -> io::Result<()> {
                Ok(())
            }
            fn clear_region(&mut self, _clear_type: ClearType) -> io::Result<()> {
                Ok(())
            }
            fn size(&self) -> io::Result<Size> {
                Ok(Size::new(80, 24))
            }
            fn window_size(&mut self) -> io::Result<WindowSize> {
                Ok(WindowSize {
                    columns_rows: Size::new(80, 24),
                    pixels: Size::new(640, 384),
                })
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut fail_term = Terminal::new(FailingDrawBackend).unwrap();
        let mut app = App::default();
        let mut sampler = demo_sampler(1);
        let shutdown = AtomicBool::new(false);
        let mut events = ScriptedEvents::new([]);
        let mut clock = || "12:00:00".to_owned();
        let draw_err = run_event_loop(
            &mut fail_term,
            &mut app,
            &mut sampler,
            &mut events,
            &shutdown,
            &mut clock,
            Duration::from_millis(5),
        )
        .unwrap_err();
        assert_eq!(draw_err.kind(), io::ErrorKind::StorageFull);
        assert!(!sampler.set_profiling(false));

        // Mid-batch zero-timeout poll failure and mid-batch EINTR recovery.
        let mut ok_term = Terminal::new(TestBackend::new(80, 24)).unwrap();
        let mut sampler2 = demo_sampler(2);
        let sig = Arc::new(AtomicBool::new(false));
        let mut batch_eintr = ScriptedEvents::new([
            ScriptStep::Event(key('j')),
            ScriptStep::PollInterruptedAndSignal(Arc::clone(&sig)),
        ]);
        run_event_loop(
            &mut ok_term,
            &mut app,
            &mut sampler2,
            &mut batch_eintr,
            &sig,
            &mut clock,
            Duration::from_millis(5),
        )
        .expect("mid-batch EINTR + signal exits cleanly");

        let mut sampler3 = demo_sampler(2);
        let mut batch_err = ScriptedEvents::new([
            ScriptStep::Event(key('j')),
            ScriptStep::PollError(io::ErrorKind::BrokenPipe),
        ]);
        let err3 = run_event_loop(
            &mut ok_term,
            &mut app,
            &mut sampler3,
            &mut batch_err,
            &shutdown,
            &mut clock,
            Duration::from_millis(5),
        )
        .unwrap_err();
        assert_eq!(err3.kind(), io::ErrorKind::BrokenPipe);
    }

    #[test]
    fn panic_cleanup_gate_restores_exactly_once_when_armed() {
        let gate = PanicCleanupGate::new();
        let calls = AtomicUsize::new(0);

        // Unarmed restore is a no-op.
        gate.restore_once(|| {
            calls.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        // Armed: panic restores once, subsequent Drop does not double-restore.
        gate.arm();
        gate.restore_once(|| {
            calls.fetch_add(1, Ordering::SeqCst);
        });
        gate.restore_once(|| {
            calls.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Re-armed for a second session: restores again once.
        gate.arm();
        gate.restore_once(|| {
            calls.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let _ = DcgmStatus::Demo;
    }
}
