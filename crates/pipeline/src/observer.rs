//! Progress and cancellation observers shared by every execution backend.
//!
//! The default observer is a zero-sized no-op: an unobserved run pays one
//! inlined `false` check and nothing else. Callers that do care install an
//! [`ExecutionObserver`] and get strictly monotonic progress even when many
//! workers report concurrently.

use std::sync::Mutex;

use fastconv_domain::ResourceBudget;

use crate::PipelineError;

/// Callbacks invoked at item/frame boundaries of a conversion run.
pub trait ExecutionObserver: Send + Sync {
    /// Whether the caller is listening. Inactive observers skip all work.
    fn is_active(&self) -> bool;

    /// Reports that `completed` items have finished out of `total` (if known).
    ///
    /// Callbacks must be lightweight and non-reentrant: the shared progress
    /// gate holds a lock while forwarding them so concurrent workers can never
    /// deliver out-of-order reports. Do not call back into the reporter or
    /// acquire other locks that the workers may hold.
    fn on_progress(&self, completed: u64, total: Option<u64>);

    /// Whether the caller requested cancellation.
    fn is_cancelled(&self) -> bool;
}

/// Zero-sized observer that discards every callback.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopObserver;

impl ExecutionObserver for NoopObserver {
    #[inline]
    fn is_active(&self) -> bool {
        false
    }

    #[inline]
    fn on_progress(&self, _completed: u64, _total: Option<u64>) {}

    #[inline]
    fn is_cancelled(&self) -> bool {
        false
    }
}

static NOOP_OBSERVER: NoopObserver = NoopObserver;

/// Budget and observer carried through one conversion run.
#[derive(Debug, Clone, Copy)]
pub struct ExecutionContext<'a, O: ExecutionObserver = NoopObserver> {
    /// Validated resource limits every backend must honour.
    pub budget: ResourceBudget,
    /// Caller-provided progress/cancellation sink.
    pub observer: &'a O,
}

impl ExecutionContext<'static, NoopObserver> {
    /// Historical desktop execution with no observer.
    #[must_use]
    pub const fn desktop_default() -> Self {
        Self {
            budget: ResourceBudget::desktop_default(),
            observer: &NOOP_OBSERVER,
        }
    }
}

impl<'a, O: ExecutionObserver> ExecutionContext<'a, O> {
    /// Creates a context from validated limits and an observer reference.
    #[must_use]
    pub const fn new(budget: ResourceBudget, observer: &'a O) -> Self {
        Self { budget, observer }
    }

    /// Attaches a different observer while keeping the budget.
    #[must_use]
    pub fn with_observer<N: ExecutionObserver>(self, observer: &'a N) -> ExecutionContext<'a, N> {
        ExecutionContext {
            budget: self.budget,
            observer,
        }
    }

    /// Replaces the budget while keeping the observer.
    #[must_use]
    pub const fn with_budget(self, budget: ResourceBudget) -> Self {
        Self { budget, ..self }
    }

    /// Returns `Err(Cancelled)` when the caller asked to stop.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::Cancelled`] when `observer.is_cancelled()` is true.
    #[inline]
    pub fn check_cancelled(&self) -> Result<(), PipelineError> {
        if self.observer.is_cancelled() {
            Err(PipelineError::Cancelled)
        } else {
            Ok(())
        }
    }

    /// Reports progress through the observer when it is active.
    pub fn report_progress(&self, completed: u64, total: Option<u64>) {
        if self.observer.is_active() {
            self.observer.on_progress(completed, total);
        }
    }
}

/// Shared, monotonic progress gate used by parallel workers.
///
/// Only the worker that advances the high-water mark forwards a callback, so
/// concurrent reports can never regress. An inactive observer short-circuits
/// before touching the mutex, which is what keeps `NoopObserver` free.
pub(crate) struct ProgressReporter<'a, O: ExecutionObserver = NoopObserver> {
    observer: &'a O,
    last: Mutex<u64>,
}

impl<'a, O: ExecutionObserver> ProgressReporter<'a, O> {
    pub(crate) fn new(observer: &'a O) -> Self {
        Self {
            observer,
            last: Mutex::new(0),
        }
    }

    pub(crate) fn from_context(ctx: &'a ExecutionContext<'_, O>) -> Self {
        Self::new(ctx.observer)
    }

    /// Forwards `completed` only if it is greater than every earlier report.
    #[inline]
    pub(crate) fn report(&self, completed: u64, total: Option<u64>) {
        if !self.observer.is_active() {
            return;
        }
        // Advancing the high-water mark and forwarding the callback are one
        // critical section: a concurrent worker can never deliver a smaller
        // report after a larger one, even if it acquires the lock first.
        let mut last = self
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if completed > *last {
            *last = completed;
            self.observer.on_progress(completed, total);
        }
    }
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::*;
    use std::mem::size_of;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    #[derive(Debug, Default)]
    struct RecordingObserver {
        seen: Mutex<Vec<u64>>,
        cancelled: AtomicU64,
    }

    impl ExecutionObserver for RecordingObserver {
        fn is_active(&self) -> bool {
            true
        }

        fn on_progress(&self, completed: u64, _total: Option<u64>) {
            if let Ok(mut seen) = self.seen.lock() {
                seen.push(completed);
            }
        }

        fn is_cancelled(&self) -> bool {
            self.cancelled.load(Ordering::Relaxed) != 0
        }
    }

    #[test]
    fn noop_observer_is_zero_sized_and_inert() {
        assert_eq!(size_of::<NoopObserver>(), 0);
        let ctx = ExecutionContext::desktop_default();
        assert!(!ctx.observer.is_active());
        assert!(!ctx.observer.is_cancelled());
        assert!(ctx.check_cancelled().is_ok());
        ctx.report_progress(1, Some(2));
        assert!(ctx.check_cancelled().is_ok());
    }

    #[test]
    fn context_preserves_budget_and_replaces_observer() {
        let observer = NoopObserver;
        let tight = ResourceBudget::mobile_preset(None, None);
        let ctx =
            ExecutionContext::new(tight, &observer).with_budget(ResourceBudget::desktop_default());
        assert_eq!(ctx.budget, ResourceBudget::desktop_default());
        let other = NoopObserver;
        let replaced = ctx.with_observer(&other);
        assert_eq!(replaced.budget, ctx.budget);
    }

    #[test]
    fn cancellation_is_reported_as_pipeline_error() {
        let observer = RecordingObserver::default();
        observer.cancelled.store(1, Ordering::Relaxed);
        let ctx = ExecutionContext::new(ResourceBudget::desktop_default(), &observer);
        assert!(matches!(
            ctx.check_cancelled(),
            Err(PipelineError::Cancelled)
        ));
    }

    #[test]
    fn progress_reports_are_strictly_monotonic_across_workers() {
        let observer = Arc::new(RecordingObserver::default());
        let reporter = Arc::new(ProgressReporter::new(observer.as_ref()));
        thread::scope(|scope| {
            for base in 0..8_u64 {
                let reporter = Arc::clone(&reporter);
                scope.spawn(move || {
                    for step in 0..64_u64 {
                        let value = base * 64 + step + 1;
                        reporter.report(value, Some(512));
                        reporter.report(value.saturating_sub(1), Some(512));
                    }
                });
            }
        });
        let seen = observer.seen.lock().map_or(Vec::new(), |seen| seen.clone());
        assert_ne!(seen, Vec::<u64>::new());
        assert!(seen.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(seen.last().copied(), Some(512));
    }

    #[test]
    fn inactive_reporter_never_invokes_the_observer() {
        let observer = NoopObserver;
        let reporter = ProgressReporter::new(&observer);
        reporter.report(9, None);
        assert_eq!(
            *reporter
                .last
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            0
        );
    }
}
