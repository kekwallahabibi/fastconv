//! Progress and cancellation observers shared by every execution backend.
//!
//! The default observer is a zero-sized no-op: an unobserved run pays one
//! inlined `false` check and nothing else. Callers that do care install an
//! [`ExecutionObserver`] and get strictly monotonic progress even when many
//! workers report concurrently.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// Throttles intra-file progress to at most ~100 updates per file.
///
/// Construction is cheap and allocation-free. An inactive observer short-
/// circuits every call before any atomic or mutex is touched, so
/// `NoopObserver` runs pay only one inlined `false` check per item. For active
/// observers a relaxed atomic gate amortises the mutex over `stride` units: a
/// hot encode/decode loop only pays one load for reports that would be
/// throttled away anyway.
///
/// A progress sink is either determinate (a known total, clamped to it) or
/// indeterminate (the source cannot predict its total; raw units are reported
/// with `total = None`).
pub(crate) struct ThrottledProgress<'a, O: ExecutionObserver = NoopObserver> {
    reporter: &'a ProgressReporter<'a, O>,
    /// Determinate work total; `None` means the source cannot predict it.
    total: Option<u64>,
    stride: u64,
    active: bool,
    /// Lock-free hint: the smallest unit count that may still be emitted.
    next_gate: AtomicU64,
    /// Highest unit count ever passed to `update` on the indeterminate path,
    /// so `finish` can flush the final tail even after throttled updates.
    seen: AtomicU64,
    state: Mutex<ThrottleState>,
}

#[derive(Debug, Default)]
struct ThrottleState {
    last_emitted: u64,
    next_emit: u64,
}

impl<'a, O: ExecutionObserver> ThrottledProgress<'a, O> {
    /// Creates a throttled reporter for `total` units of work.
    ///
    /// A zero total stays inert: there is nothing to measure against.
    #[must_use]
    pub(crate) fn new(reporter: &'a ProgressReporter<'a, O>, total: u64) -> Self {
        // With no listener, or with an unknown total, there is nothing to
        // throttle: keep the hot path free of locks and allocations.
        let active = reporter.observer.is_active() && total > 0;
        Self {
            reporter,
            total: (total > 0).then_some(total),
            stride: (total / 100).max(1),
            active,
            next_gate: AtomicU64::new(0),
            seen: AtomicU64::new(0),
            state: Mutex::new(ThrottleState::default()),
        }
    }

    /// Creates a throttled reporter for a source whose total is unknown.
    ///
    /// The first reported unit is forwarded promptly; later ones are spaced by
    /// `stride` (at least one) so a fast decoder cannot flood the observer.
    #[must_use]
    pub(crate) fn new_indeterminate(reporter: &'a ProgressReporter<'a, O>, stride: u64) -> Self {
        Self {
            reporter,
            total: None,
            stride: stride.max(1),
            active: reporter.observer.is_active(),
            next_gate: AtomicU64::new(0),
            seen: AtomicU64::new(0),
            state: Mutex::new(ThrottleState::default()),
        }
    }

    /// Picks determinate throttling for a known positive total and
    /// indeterminate throttling otherwise.
    #[must_use]
    pub(crate) fn for_total(
        reporter: &'a ProgressReporter<'a, O>,
        total: Option<u64>,
        indeterminate_stride: u64,
    ) -> Self {
        match total {
            Some(total) if total > 0 => Self::new(reporter, total),
            _ => Self::new_indeterminate(reporter, indeterminate_stride),
        }
    }

    /// Whether intra-file reporting is active for this file.
    #[must_use]
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    /// Reports `completed` units, throttled and (when determinate) clamped to
    /// `[0, total]`.
    #[inline]
    pub(crate) fn update(&self, completed: u64) {
        if !self.active {
            return;
        }
        match self.total {
            Some(total) => self.update_determinate(completed, total),
            None => self.update_indeterminate(completed),
        }
    }

    /// Reports read-phase work while reserving the last tenth of a known total
    /// for the encode phase, so the bar never shows 100% before the output is
    /// committed. Unknown totals report their raw unit count unchanged.
    #[inline]
    pub(crate) fn update_before_encode(&self, completed: u64) {
        match self.total {
            // Overflow-safe 90% headroom: `total * 9 / 10` saturates early for
            // large totals, while subtracting the last tenth never does. A
            // total of 1 keeps the single unit for the final commit.
            Some(total) => self.update(completed.min(total.saturating_sub((total / 10).max(1)))),
            None => self.update(completed),
        }
    }

    /// Reports pre-commit work, capped at 99% of a known total.
    ///
    /// Muxing and the final rename still follow every worker report, so the bar
    /// must never read 100% before [`Self::finish`] runs after the commit. One
    /// unit of headroom is not enough: the GUI rounds the fraction to the
    /// nearest percent, so 249/250 would already display as 100%. Capping at
    /// 99% keeps every pre-commit display at 99% or less.
    /// Unknown totals report their raw unit count unchanged.
    #[inline]
    pub(crate) fn update_before_commit(&self, completed: u64) {
        match self.total {
            // `saturating_mul` keeps a huge total from wrapping; the division
            // still yields at most `total`, and for a total of 1 or 2 it is 0.
            Some(total) => self.update(completed.min(total.saturating_mul(99) / 100)),
            None => self.update(completed),
        }
    }

    fn update_determinate(&self, completed: u64, total: u64) {
        let clamped = completed.min(total);
        // Stride-amortized fast path: below the gate nothing can be emitted,
        // except the final total which must always reach the observer.
        if clamped < self.next_gate.load(Ordering::Relaxed) && clamped != total {
            return;
        }
        let mut state = self.lock_state();
        if clamped <= state.last_emitted || (clamped < state.next_emit && clamped != total) {
            return;
        }
        state.last_emitted = clamped;
        state.next_emit = clamped.saturating_add(self.stride);
        self.next_gate.fetch_max(state.next_emit, Ordering::Relaxed);
        drop(state);
        // Forward through the shared gate so item-level and intra-file reports
        // can never regress one another under concurrent delivery.
        self.reporter.report(clamped, Some(total));
    }

    fn update_indeterminate(&self, completed: u64) {
        if completed == 0 {
            return;
        }
        // Track the high-water mark even when this report is throttled away,
        // so `finish` can flush the tail instead of losing the last units.
        self.seen.fetch_max(completed, Ordering::Release);
        if completed < self.next_gate.load(Ordering::Relaxed) {
            return;
        }
        let mut state = self.lock_state();
        if completed <= state.last_emitted
            || (state.last_emitted > 0 && completed < state.next_emit)
        {
            return;
        }
        state.last_emitted = completed;
        state.next_emit = completed.saturating_add(self.stride);
        self.next_gate.fetch_max(state.next_emit, Ordering::Relaxed);
        drop(state);
        self.reporter.report(completed, None);
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, ThrottleState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Emits the final report when needed and returns whether intra-file
    /// progress was emitted.
    ///
    /// Determinate sinks emit `(total, Some(total))`. Indeterminate sinks flush
    /// the highest observed unit count as `(last_seen, None)`; they return
    /// `false` when no unit was ever reported so the caller can fall back to the
    /// usual `(1, Some(1))` item-level report instead of regressing the bar.
    ///
    /// Callers use the return value to decide whether the trailing
    /// `(1, Some(1))` item-level report must be skipped.
    pub(crate) fn finish(&self) -> bool {
        if !self.active {
            return false;
        }
        let Some(total) = self.total else {
            let seen = self.seen.load(Ordering::Acquire);
            let mut state = self.lock_state();
            let tail = if seen > state.last_emitted {
                state.last_emitted = seen;
                Some(seen)
            } else {
                None
            };
            let emitted = state.last_emitted > 0;
            drop(state);
            if let Some(tail) = tail {
                self.reporter.report(tail, None);
            }
            return emitted;
        };
        self.reporter.report(total, Some(total));
        true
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

    #[derive(Debug, Default)]
    struct PairRecordingObserver {
        seen: Mutex<Vec<(u64, Option<u64>)>>,
    }

    impl ExecutionObserver for PairRecordingObserver {
        fn is_active(&self) -> bool {
            true
        }

        fn on_progress(&self, completed: u64, total: Option<u64>) {
            if let Ok(mut seen) = self.seen.lock() {
                seen.push((completed, total));
            }
        }

        fn is_cancelled(&self) -> bool {
            false
        }
    }

    fn seen_pairs(observer: &PairRecordingObserver) -> Vec<(u64, Option<u64>)> {
        observer.seen.lock().map_or(Vec::new(), |seen| seen.clone())
    }

    #[test]
    fn throttled_progress_throttles_and_stays_monotonic() {
        let observer = PairRecordingObserver::default();
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::new(&reporter, 1_000);
        assert!(progress.is_active());
        for step in 1..=1_000_u64 {
            progress.update(step);
        }
        assert!(progress.finish());
        let seen = seen_pairs(&observer);
        assert_ne!(seen, Vec::new());
        assert!(
            seen.len() <= 101,
            "expected at most ~100 updates, got {}",
            seen.len()
        );
        assert!(seen.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert!(seen.iter().all(|&(completed, total)| total == Some(1_000)));
        assert_eq!(seen.last(), Some(&(1_000, Some(1_000))));
    }

    #[test]
    fn throttled_progress_clamps_and_never_regresses() {
        let observer = PairRecordingObserver::default();
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::new(&reporter, 10);
        progress.update(5);
        progress.update(3); // regression must be ignored
        progress.update(u64::MAX); // clamped to total
        progress.update(9); // regression must be ignored
        assert!(progress.finish());
        assert_eq!(seen_pairs(&observer), vec![(5, Some(10)), (10, Some(10))]);
    }

    #[test]
    fn throttled_progress_finish_emits_total_on_untouched_file() {
        let observer = PairRecordingObserver::default();
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::new(&reporter, 7);
        assert!(progress.finish());
        assert_eq!(seen_pairs(&observer), vec![(7, Some(7))]);
    }

    #[test]
    fn throttled_progress_with_zero_total_is_inert() {
        let observer = PairRecordingObserver::default();
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::new(&reporter, 0);
        assert!(!progress.is_active());
        progress.update(4);
        progress.update(u64::MAX);
        assert!(!progress.finish());
        assert_eq!(seen_pairs(&observer), Vec::new());
    }

    #[test]
    fn throttled_progress_with_inactive_observer_is_inert() {
        let observer = NoopObserver;
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::new(&reporter, 100);
        assert!(!progress.is_active());
        progress.update(50);
        assert!(!progress.finish());
    }

    #[test]
    fn indeterminate_progress_emits_first_unit_promptly_then_throttles() {
        let observer = PairRecordingObserver::default();
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::new_indeterminate(&reporter, 10);
        assert!(progress.is_active());
        progress.update(1);
        for step in 2..=9_u64 {
            progress.update(step);
        }
        progress.update(11);
        assert!(progress.finish());
        assert_eq!(seen_pairs(&observer), vec![(1, None), (11, None)]);
    }

    #[test]
    fn indeterminate_progress_finish_flushes_the_throttled_tail() {
        let observer = PairRecordingObserver::default();
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::new_indeterminate(&reporter, 16);
        progress.update(1);
        progress.update(5); // throttled, but remembered
        assert!(progress.finish());
        assert_eq!(seen_pairs(&observer), vec![(1, None), (5, None)]);
    }

    #[test]
    fn indeterminate_progress_without_units_reports_nothing() {
        let observer = PairRecordingObserver::default();
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::new_indeterminate(&reporter, 4);
        progress.update(0);
        assert!(
            !progress.finish(),
            "no unit was ever reported, so the caller must fall back to (1, Some(1))"
        );
        assert_eq!(seen_pairs(&observer), Vec::new());
    }

    #[test]
    fn for_total_switches_between_determinate_and_indeterminate() {
        let determinate_observer = PairRecordingObserver::default();
        let determinate_reporter = ProgressReporter::new(&determinate_observer);
        let determinate = ThrottledProgress::for_total(&determinate_reporter, Some(100), 7);
        determinate.update(50);
        assert!(determinate.finish());
        assert_eq!(
            seen_pairs(&determinate_observer),
            vec![(50, Some(100)), (100, Some(100))]
        );

        let zero_observer = PairRecordingObserver::default();
        let zero_reporter = ProgressReporter::new(&zero_observer);
        let zero = ThrottledProgress::for_total(&zero_reporter, Some(0), 7);
        zero.update(3);
        assert!(zero.finish());
        assert_eq!(seen_pairs(&zero_observer), vec![(3, None)]);

        let unknown_observer = PairRecordingObserver::default();
        let unknown_reporter = ProgressReporter::new(&unknown_observer);
        let unknown = ThrottledProgress::for_total(&unknown_reporter, None, 7);
        unknown.update(2);
        assert!(unknown.finish());
        assert_eq!(seen_pairs(&unknown_observer), vec![(2, None)]);
    }

    #[test]
    fn update_before_encode_leaves_headroom_for_the_final_commit() {
        let observer = PairRecordingObserver::default();
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::new(&reporter, 1_000);
        progress.update_before_encode(1_000);
        assert!(progress.finish());
        let seen = seen_pairs(&observer);
        assert_eq!(
            seen,
            vec![(900, Some(1_000)), (1_000, Some(1_000))],
            "the read phase must never claim the full total before encoding"
        );
    }

    #[test]
    fn update_before_commit_never_rounds_up_to_a_hundred_percent() {
        let observer = PairRecordingObserver::default();
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::new(&reporter, 250);
        // 249/250 would display as 100% after the GUI rounds; 99% does not.
        progress.update_before_commit(250);
        assert!(progress.finish());
        assert_eq!(
            seen_pairs(&observer),
            vec![(247, Some(250)), (250, Some(250))],
            "the committed output, not a worker report, must complete the bar"
        );
    }

    #[test]
    fn indeterminate_progress_with_inactive_observer_is_inert() {
        let observer = NoopObserver;
        let reporter = ProgressReporter::new(&observer);
        let progress = ThrottledProgress::for_total(&reporter, None, 4);
        assert!(!progress.is_active());
        progress.update(9);
        assert!(!progress.finish());
    }
}
