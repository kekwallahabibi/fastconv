#![forbid(unsafe_code)]

//! Minimal bounded `spawn_blocking` replacement for the COSMIC GUI.
//!
//! A small fixed-size worker pool (started lazily, restarted after
//! [`shutdown`]) executes queued closures and returns a [`BlockingTask`]
//! future per call. Excess closures queue inside the pool instead of
//! spawning unbounded OS threads, mirroring the bounded blocking pool the
//! call sites previously got from `tokio`. The worker stores its outcome
//! in a shared slot and wakes the most recently registered [`Waker`];
//! panics are caught with `catch_unwind` and surface as [`JoinError`],
//! including the panic message when one is extractable. The default panic
//! hook still prints the panic payload to stderr before it is caught, so
//! diagnostics are not lost.
//!
//! [`shutdown`] drains the queue and joins the workers; `run_with_paths`
//! calls it after the iced event loop returns so in-flight jobs finish
//! (releasing staging artifacts and reservations) instead of being killed
//! mid-flight at process exit, matching the previous tokio runtime drop.

use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};
use std::thread::JoinHandle;

/// Maximum number of pooled worker threads. Conversions are already
/// serialized by the GUI's `running` flags; this bounds concurrent
/// probes/scans/open-folder calls that previously had no cap at all.
const MAX_WORKERS: usize = 8;

/// Error returned when a blocking task cannot deliver its value: either the
/// closure panicked or no worker thread could be started.
#[derive(Debug)]
pub struct JoinError {
    kind: JoinErrorKind,
}

#[derive(Debug)]
enum JoinErrorKind {
    /// Panic message extracted from the payload; empty when the payload
    /// carried no `&str`/`String` message.
    Panicked(String),
    SpawnFailed(io::Error),
}

impl JoinError {
    fn panicked(message: String) -> Self {
        Self {
            kind: JoinErrorKind::Panicked(message),
        }
    }

    fn spawn_failed(error: io::Error) -> Self {
        Self {
            kind: JoinErrorKind::SpawnFailed(error),
        }
    }

    /// Whether the blocking closure panicked.
    #[must_use]
    #[allow(
        dead_code,
        reason = "kept as the crate's JoinError predicate; current call sites only branch on Err(..)"
    )]
    pub fn is_panic(&self) -> bool {
        matches!(self.kind, JoinErrorKind::Panicked(_))
    }
}

impl fmt::Display for JoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            JoinErrorKind::Panicked(message) if message.is_empty() => f.write_str("task panicked"),
            JoinErrorKind::Panicked(message) => write!(f, "task panicked: {message}"),
            JoinErrorKind::SpawnFailed(error) => {
                write!(f, "failed to spawn blocking worker thread: {error}")
            }
        }
    }
}

impl std::error::Error for JoinError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            JoinErrorKind::Panicked(_) => None,
            JoinErrorKind::SpawnFailed(error) => Some(error),
        }
    }
}

struct Slot<T> {
    outcome: Option<Result<T, JoinError>>,
    waker: Option<Waker>,
}

/// Future returned by [`spawn_blocking`]. Resolves to the closure's return
/// value, or [`JoinError`] when the closure panicked or no worker could be
/// started. Like a `tokio` blocking `JoinHandle`, it must be awaited at
/// most once: polling again after `Poll::Ready` is a contract violation.
/// Dropping the future detaches the job: the closure still runs to
/// completion while the process (or pool [`shutdown`]) stays alive.
pub struct BlockingTask<T> {
    shared: Arc<Mutex<Slot<T>>>,
}

impl<T> Future for BlockingTask<T> {
    type Output = Result<T, JoinError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut slot = lock_slot(&self.shared);
        if let Some(outcome) = slot.outcome.take() {
            return Poll::Ready(outcome);
        }
        let needs_waker = match &slot.waker {
            Some(waker) => !waker.will_wake(cx.waker()),
            None => true,
        };
        if needs_waker {
            slot.waker = Some(cx.waker().clone());
        }
        Poll::Pending
    }
}

fn lock_slot<T>(slot: &Mutex<Slot<T>>) -> MutexGuard<'_, Slot<T>> {
    // A poisoned slot can only mean a thread panicked while holding the lock
    // across the brief outcome/waker assignments below; the slot contents
    // stay consistent, so recover the guard instead of panicking again.
    match slot.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Publishes the outcome and wakes the registered poller, if any.
fn publish<T>(shared: &Arc<Mutex<Slot<T>>>, outcome: Result<T, JoinError>) {
    let waker = {
        let mut slot = lock_slot(shared);
        slot.outcome = Some(outcome);
        slot.waker.take()
    };
    if let Some(waker) = waker {
        waker.wake();
    }
}

/// Backstop guaranteeing the slot is published even when unwinding leaves
/// the job abnormally (e.g. the caught panic payload itself panics while
/// being dropped): an unpublished slot would hang the awaiting future
/// forever and latch the GUI's running/pending flags.
struct CompletionGuard<T> {
    shared: Arc<Mutex<Slot<T>>>,
    completed: bool,
}

impl<T> Drop for CompletionGuard<T> {
    fn drop(&mut self) {
        if !self.completed {
            publish(&self.shared, Err(JoinError::panicked(String::new())));
        }
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        String::new()
    }
}

type Job = Box<dyn FnOnce() + Send + 'static>;

struct PoolState {
    queue: VecDeque<Job>,
    handles: Vec<JoinHandle<()>>,
    accepting: bool,
}

struct Pool {
    state: Mutex<PoolState>,
    available: Condvar,
}

static POOL: LazyLock<Pool> = LazyLock::new(|| Pool {
    state: Mutex::new(PoolState {
        queue: VecDeque::new(),
        handles: Vec::new(),
        accepting: true,
    }),
    available: Condvar::new(),
});

fn lock_pool() -> MutexGuard<'static, PoolState> {
    match POOL.state.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn wait_pool(guard: MutexGuard<'_, PoolState>) -> MutexGuard<'_, PoolState> {
    match POOL.available.wait(guard) {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn worker_loop() {
    loop {
        let job = {
            let mut state = lock_pool();
            loop {
                if let Some(job) = state.queue.pop_front() {
                    break job;
                }
                if !state.accepting {
                    return;
                }
                state = wait_pool(state);
            }
        };
        // Backstop: job closures already publish their own outcome (see
        // CompletionGuard), but a secondary unwind (e.g. from dropping a
        // panic payload) must not kill the pooled worker.
        match catch_unwind(AssertUnwindSafe(job)) {
            Ok(()) | Err(_) => {}
        }
    }
}

/// Starts the pooled workers if none are running. Returns `Err` only when
/// not a single worker could be spawned; partial spawns still leave a
/// usable (smaller) pool behind.
fn ensure_workers(state: &mut PoolState) -> Result<(), io::Error> {
    state.accepting = true;
    if !state.handles.is_empty() {
        return Ok(());
    }
    let mut first_error: Option<io::Error> = None;
    for _ in 0..MAX_WORKERS {
        match std::thread::Builder::new()
            .name("fastconv-blocking-worker".to_owned())
            .spawn(worker_loop)
        {
            Ok(handle) => state.handles.push(handle),
            Err(error) => {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
    }
    if state.handles.is_empty() {
        match first_error {
            Some(error) => Err(error),
            None => Err(io::Error::other("no workers spawned")),
        }
    } else {
        Ok(())
    }
}

/// Drains queued jobs, stops accepting new ones, and joins all workers.
/// A later [`spawn_blocking`] lazily restarts the pool. Blocks until
/// in-flight jobs finish, matching the previous tokio runtime drop.
pub fn shutdown() {
    let handles = {
        let mut state = lock_pool();
        state.accepting = false;
        std::mem::take(&mut state.handles)
    };
    POOL.available.notify_all();
    for handle in handles {
        match handle.join() {
            Ok(()) | Err(_) => {}
        }
    }
}

/// Queue `work` on the bounded worker pool and return a future for its
/// result. The closure is executed at most once. A panic inside it (or a
/// failure to start any worker) resolves the future to
/// `Err(`[`JoinError`]`)` rather than unwinding into the polling executor.
#[must_use]
pub fn spawn_blocking<F, T>(work: F) -> BlockingTask<T>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let shared = Arc::new(Mutex::new(Slot {
        outcome: None,
        waker: None,
    }));
    let job_shared = Arc::clone(&shared);
    let job: Job = Box::new(move || {
        let mut guard = CompletionGuard {
            shared: Arc::clone(&job_shared),
            completed: false,
        };
        let outcome = match catch_unwind(AssertUnwindSafe(work)) {
            Ok(value) => Ok(value),
            Err(payload) => Err(JoinError::panicked(panic_message(&*payload))),
        };
        publish(&job_shared, outcome);
        guard.completed = true;
    });
    {
        let mut state = lock_pool();
        match ensure_workers(&mut state) {
            Ok(()) => {
                state.queue.push_back(job);
                POOL.available.notify_one();
            }
            Err(error) => {
                drop(state);
                publish(&shared, Err(JoinError::spawn_failed(error)));
            }
        }
    }
    BlockingTask { shared }
}

#[cfg(test)]
mod tests {
    use super::spawn_blocking;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::task::{Context, Poll, Wake, Waker};
    use std::time::{Duration, Instant};

    struct Notify {
        signalled: Mutex<bool>,
        condvar: Condvar,
    }

    impl Notify {
        fn new() -> Self {
            Self {
                signalled: Mutex::new(false),
                condvar: Condvar::new(),
            }
        }

        fn is_signalled(&self) -> bool {
            match self.signalled.lock() {
                Ok(guard) => *guard,
                Err(poisoned) => *poisoned.into_inner(),
            }
        }

        /// Waits until signalled or the deadline passes; returns validity.
        fn wait_until(&self, deadline: Instant) -> bool {
            let mut signalled = match self.signalled.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            while !*signalled {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return *signalled;
                }
                match self.condvar.wait_timeout(signalled, remaining) {
                    Ok((guard, _timed_out)) => signalled = guard,
                    Err(poisoned) => signalled = poisoned.into_inner().0,
                }
            }
            *signalled = false;
            true
        }
    }

    impl Wake for Notify {
        fn wake(self: Arc<Self>) {
            let mut signalled = match self.signalled.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            *signalled = true;
            self.condvar.notify_all();
        }
    }

    fn block_on<F: Future>(future: F) -> F::Output {
        let notify = Arc::new(Notify::new());
        let waker = Waker::from(Arc::clone(&notify));
        let mut context = Context::from_waker(&waker);
        let mut future = Box::pin(future);
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match Pin::as_mut(&mut future).poll(&mut context) {
                Poll::Ready(output) => return output,
                Poll::Pending => {
                    let woke = notify.wait_until(deadline);
                    assert!(woke, "lost wakeup: blocking task never signalled");
                }
            }
        }
    }

    /// Gate holding a worker closure until the test releases it, so the
    /// first poll deterministically observes `Poll::Pending`.
    struct Gate {
        released: Mutex<bool>,
        condvar: Condvar,
    }

    impl Gate {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                released: Mutex::new(false),
                condvar: Condvar::new(),
            })
        }

        fn wait(&self) {
            let mut released = match self.released.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            while !*released {
                released = match self.condvar.wait(released) {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
        }

        fn release(&self) {
            let mut released = match self.released.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            *released = true;
            self.condvar.notify_all();
        }
    }

    #[test]
    fn returns_the_closure_value() {
        let output = block_on(spawn_blocking(|| 40 + 2));
        assert!(matches!(output, Ok(42)), "expected Ok(42), got {output:?}");
    }

    #[test]
    fn wakes_the_poller_and_replaces_stale_wakers() {
        let gate = Gate::new();
        let worker_gate = Arc::clone(&gate);
        let mut future = Box::pin(spawn_blocking(move || {
            worker_gate.wait();
            "done"
        }));
        let first = Arc::new(Notify::new());
        let first_waker = Waker::from(Arc::clone(&first));
        let mut first_context = Context::from_waker(&first_waker);
        assert!(
            matches!(
                Pin::as_mut(&mut future).poll(&mut first_context),
                Poll::Pending
            ),
            "gated worker must leave the future pending"
        );
        let second = Arc::new(Notify::new());
        let second_waker = Waker::from(Arc::clone(&second));
        let mut second_context = Context::from_waker(&second_waker);
        assert!(
            matches!(
                Pin::as_mut(&mut future).poll(&mut second_context),
                Poll::Pending
            ),
            "gated worker must stay pending on re-poll"
        );
        gate.release();
        let deadline = Instant::now() + Duration::from_secs(10);
        // The replacement waker must be signalled before any further poll:
        // polling first could read Ready without ever proving the wake,
        // letting a lost-replacement-wake regression pass silently. The
        // worker publishes its outcome before waking, so the poll below
        // deterministically observes Ready.
        let woke = second.wait_until(deadline);
        assert!(woke, "replacement waker was never signalled");
        let output = loop {
            match Pin::as_mut(&mut future).poll(&mut second_context) {
                Poll::Ready(output) => break output,
                Poll::Pending => {
                    let woke = second.wait_until(deadline);
                    assert!(woke, "replacement waker was never signalled");
                }
            }
        };
        assert!(
            matches!(output, Ok("done")),
            "expected Ok(\"done\"), got {output:?}"
        );
        assert!(
            !first.is_signalled(),
            "stale waker must not be woken after replacement"
        );
    }

    #[test]
    fn dropping_the_future_detaches_the_job() {
        let gate = Gate::new();
        let finished = Arc::new(AtomicBool::new(false));
        let worker_gate = Arc::clone(&gate);
        let worker_finished = Arc::clone(&finished);
        let future = spawn_blocking(move || {
            worker_gate.wait();
            worker_finished.store(true, Ordering::SeqCst);
        });
        drop(future);
        gate.release();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !finished.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            finished.load(Ordering::SeqCst),
            "detached job must run to completion after the future is dropped"
        );
    }

    #[test]
    fn panic_surfaces_as_join_error_not_unwind() {
        let output = block_on(spawn_blocking(|| -> u32 {
            // Index past the end of a one-element slice: a genuine panic on
            // the worker thread without an explicit `panic!` (denied here).
            let values = [7_u32];
            values[std::hint::black_box(1)]
        }));
        match output {
            Err(error) => {
                assert!(error.is_panic());
                assert!(
                    error.to_string().starts_with("task panicked"),
                    "unexpected panic message: {error}"
                );
            }
            Ok(value) => assert_eq!(value, u32::MAX, "panicking task must not succeed"),
        }
    }
}
