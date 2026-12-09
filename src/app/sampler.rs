// src/app/sampler.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Dedicated background sampler thread isolating blocking `DCGM`/`NVML` calls from `UI` input.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::snapshot::Snapshot;
use crate::source::{Source, SourceError};

const MIN_INTERVAL: Duration = Duration::from_millis(10);

/// Control command sent from the `UI` thread to the background [`Sampler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerCmd {
    /// Enable (`true`) or release (`false`) `DCGM` profiling counter watches.
    SetProfiling(bool),
    /// Terminate the sampler loop and drop the underlying [`Source`].
    Shutdown,
}

/// Asynchronous message emitted by the background [`Sampler`] to the `UI` thread.
#[derive(Debug)]
pub enum SamplerEvent {
    /// Newly collected node [`Snapshot`].
    Snapshot(Box<Snapshot>),
    /// Outcome of a [`SamplerCmd::SetProfiling`] request for `requested`.
    ProfilingResult {
        /// Desired profiling state sent in the request.
        requested: bool,
        /// Outcome returned by [`Source::set_profiling`].
        result: Result<(), SourceError>,
    },
}

/// Handle to the `"smtop-sampler"` worker thread; joins and tears down watches on [`Drop`].
#[derive(Debug)]
pub struct Sampler {
    cmd_tx: Option<Sender<SamplerCmd>>,
    event_rx: Receiver<SamplerEvent>,
    worker: Option<JoinHandle<()>>,
}

impl Sampler {
    /// Spawns `"smtop-sampler"` to poll `source` every `interval`.
    #[must_use]
    pub fn spawn(source: Box<dyn Source>, interval: Duration) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        let tick = interval.max(MIN_INTERVAL);
        let worker = thread::Builder::new()
            .name("smtop-sampler".to_owned())
            .spawn(move || sampler_loop(source, tick, &cmd_rx, &event_tx))
            .ok();
        let active_tx = worker.is_some().then_some(cmd_tx);
        Self {
            cmd_tx: active_tx,
            event_rx,
            worker,
        }
    }

    /// Sends `cmd` to the background sampler thread, returning `true` if delivered.
    #[must_use]
    pub fn send(&self, cmd: SamplerCmd) -> bool {
        self.cmd_tx.as_ref().is_some_and(|tx| tx.send(cmd).is_ok())
    }

    /// Requests an immediate profiling watch toggle (`p` key) on the sampler thread.
    #[must_use]
    pub fn set_profiling(&self, enabled: bool) -> bool {
        self.send(SamplerCmd::SetProfiling(enabled))
    }

    /// Receives the next queued [`SamplerEvent`] without blocking, if any.
    #[must_use]
    pub fn try_recv(&self) -> Option<SamplerEvent> {
        self.event_rx.try_recv().ok()
    }

    /// Waits up to `timeout` for the next [`SamplerEvent`].
    #[must_use]
    pub fn recv_timeout(&self, timeout: Duration) -> Option<SamplerEvent> {
        self.event_rx.recv_timeout(timeout).ok()
    }

    /// Signals shutdown and joins the background thread so [`Source`] drops deterministically.
    pub fn shutdown(&mut self) {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(SamplerCmd::Shutdown);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn emit_sample(source: &mut dyn Source, event_tx: &Sender<SamplerEvent>) -> bool {
    match source.sample() {
        Ok(snap) => event_tx
            .send(SamplerEvent::Snapshot(Box::new(snap)))
            .is_ok(),
        Err(_) => true,
    }
}

fn sampler_loop(
    mut source: Box<dyn Source>,
    tick: Duration,
    cmd_rx: &Receiver<SamplerCmd>,
    event_tx: &Sender<SamplerEvent>,
) {
    if !emit_sample(&mut *source, event_tx) {
        return;
    }
    let mut next_tick = Instant::now() + tick;
    loop {
        let remaining = next_tick.saturating_duration_since(Instant::now());
        match cmd_rx.recv_timeout(remaining) {
            Ok(SamplerCmd::SetProfiling(on)) => {
                let res = source.set_profiling(on);
                let ok = res.is_ok();
                if event_tx
                    .send(SamplerEvent::ProfilingResult {
                        requested: on,
                        result: res,
                    })
                    .is_err()
                {
                    return;
                }
                if ok && !emit_sample(&mut *source, event_tx) {
                    return;
                }
            }
            Ok(SamplerCmd::Shutdown) | Err(RecvTimeoutError::Disconnected) => return,
            Err(RecvTimeoutError::Timeout) => {
                if !emit_sample(&mut *source, event_tx) {
                    return;
                }
                let now = Instant::now();
                next_tick += tick;
                if next_tick <= now {
                    next_tick = now + tick;
                }
            }
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Instant;

    use super::*;
    use crate::cli::Scenario;
    use crate::snapshot::DcgmStatus;
    use crate::source::demo::{DemoConfig, DemoSource};

    struct InstrumentedSource {
        inner: DemoSource,
        thread_name_tx: Option<Sender<String>>,
        fail_next_sample: bool,
        fail_set_profiling: bool,
        sample_calls: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
    }

    impl Source for InstrumentedSource {
        fn sample(&mut self) -> Result<Snapshot, SourceError> {
            self.sample_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = self.thread_name_tx.take() {
                let name = std::thread::current().name().unwrap_or("").to_owned();
                let _ = tx.send(name);
            }
            if self.fail_next_sample {
                self.fail_next_sample = false;
                return Err(SourceError::Other("transient sample failure".into()));
            }
            self.inner.sample()
        }

        fn set_profiling(&mut self, on: bool) -> Result<(), SourceError> {
            if self.fail_set_profiling {
                return Err(SourceError::HostEngineLost);
            }
            self.inner.set_profiling(on)
        }
    }

    impl Drop for InstrumentedSource {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn sampler_runs_on_named_thread_emits_initial_snapshot_and_joins_on_drop() {
        let (name_tx, name_rx) = mpsc::channel();
        let dropped = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let src = InstrumentedSource {
            inner: DemoSource::new(DemoConfig {
                scenario: Scenario::Train,
                gpus: 2,
                mig: false,
            }),
            thread_name_tx: Some(name_tx),
            fail_next_sample: false,
            fail_set_profiling: false,
            sample_calls: Arc::clone(&calls),
            dropped: Arc::clone(&dropped),
        };

        let start = Instant::now();
        let sampler = Sampler::spawn(Box::new(src), Duration::from_secs(60));
        let first = sampler
            .recv_timeout(Duration::from_secs(2))
            .expect("initial snapshot should arrive immediately");
        let SamplerEvent::Snapshot(snap) = first else {
            panic!("expected Snapshot event");
        };
        assert_eq!(snap.dcgm, DcgmStatus::Demo);
        assert_eq!(snap.gpus.len(), 2);
        assert_eq!(
            name_rx.recv_timeout(Duration::from_secs(1)).unwrap(),
            "smtop-sampler"
        );

        drop(sampler);
        assert!(
            dropped.load(Ordering::SeqCst),
            "Drop must join worker and drop Source deterministically"
        );
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "Shutdown must interrupt 60s interval sleep immediately"
        );
    }

    #[test]
    fn set_profiling_executes_immediately_without_waiting_for_long_interval() {
        let dropped = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let src = InstrumentedSource {
            inner: DemoSource::new(DemoConfig {
                scenario: Scenario::Train,
                gpus: 1,
                mig: false,
            }),
            thread_name_tx: None,
            fail_next_sample: false,
            fail_set_profiling: false,
            sample_calls: Arc::clone(&calls),
            dropped: Arc::clone(&dropped),
        };

        let mut sampler = Sampler::spawn(Box::new(src), Duration::from_secs(60));
        assert!(matches!(
            sampler.recv_timeout(Duration::from_secs(2)),
            Some(SamplerEvent::Snapshot(_))
        ));

        let toggled_at = Instant::now();
        assert!(sampler.set_profiling(false));
        let prof_ev = sampler
            .recv_timeout(Duration::from_secs(2))
            .expect("ProfilingResult should arrive immediately");
        assert!(matches!(
            prof_ev,
            SamplerEvent::ProfilingResult {
                requested: false,
                result: Ok(()),
            }
        ));

        let snap_ev = sampler
            .recv_timeout(Duration::from_secs(2))
            .expect("Updated snapshot after profiling toggle should arrive immediately");
        let SamplerEvent::Snapshot(released_snap) = snap_ev else {
            panic!("expected Snapshot after profiling release");
        };
        assert_eq!(released_snap.dcgm, DcgmStatus::ProfilingReleased);
        assert!(sampler.try_recv().is_none());
        assert!(toggled_at.elapsed() < Duration::from_secs(2));

        sampler.shutdown();
        assert!(!sampler.set_profiling(true));
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn sampler_survives_transient_errors_zero_interval_and_reports_profiling_errors() {
        let dropped = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let src = InstrumentedSource {
            inner: DemoSource::new(DemoConfig {
                scenario: Scenario::Infer,
                gpus: 1,
                mig: false,
            }),
            thread_name_tx: None,
            fail_next_sample: true,
            fail_set_profiling: true,
            sample_calls: Arc::clone(&calls),
            dropped: Arc::clone(&dropped),
        };

        // Duration::ZERO is safely clamped to a positive floor; tick 1 fails transiently, tick 2 succeeds.
        let sampler = Sampler::spawn(Box::new(src), Duration::ZERO);
        let recovered = sampler
            .recv_timeout(Duration::from_secs(2))
            .expect("tick 2 should recover after transient tick 1 error");
        assert!(matches!(recovered, SamplerEvent::Snapshot(_)));
        assert!(calls.load(Ordering::SeqCst) >= 2);

        assert!(sampler.set_profiling(false));
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut saw_err = false;
        while Instant::now() < deadline {
            if let Some(SamplerEvent::ProfilingResult {
                requested: false,
                result: Err(SourceError::HostEngineLost),
            }) = sampler.recv_timeout(Duration::from_millis(200))
            {
                saw_err = true;
                break;
            }
        }
        assert!(saw_err, "expected ProfilingResult(Err(HostEngineLost))");
    }
}
