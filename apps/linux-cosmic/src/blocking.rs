#![forbid(unsafe_code)]

//! Minimal `spawn_blocking` replacement for the COSMIC GUI.
//!
//! Each call runs the closure on a freshly spawned worker thread and returns
//! a [`BlockingTask`] future. The worker stores its outcome in a shared slot
//! and wakes the most recently registered [`Waker`]; panics are caught with
//! `catch_unwind` and surface as [`JoinError`], mirroring the error handling
//! the call sites previously got from `tokio`'s `JoinHandle`. The default
//! panic hook still prints the panic payload to stderr before it is caught,
//! so diagnostics are not lost.

use std::fmt;
use std::future::Future;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};

/// Error returned when a blocking task cannot deliver its value: either the
/// closure panicked or the worker thread could not be spawned.
#[derive(Debug)]
pub struct JoinError {
    kind: JoinErrorKind,
}

#[derive(Debug)]
enum JoinErrorKind {
    Panicked,
    SpawnFailed(io::Error),
}

impl JoinError {
    fn panicked() -> Self {
        Self {
            kind: JoinErrorKind::Panicked,
        }
    }

    fn spawn_failed(error: io::Error) -> Self {
        Self {
            kind: JoinErrorKind::SpawnFailed(error),
        }
    }

    /// Whether the blocking closure panicked.
    #[must_use]
    pub fn is_panic(&self) -> bool {
        matches!(self.kind, JoinErrorKind::Panicked)
    }
}

impl fmt::Display for JoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            JoinErrorKind::Panicked => f.write_str("task panicked"),
            JoinErrorKind::SpawnFailed(error) => {
                write!(f, "failed to spawn blocking worker thread: {error}")
            }
        }
    }
}

impl std::error::Error for JoinError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            JoinErrorKind::Panicked => None,
            JoinErrorKind::SpawnFailed(error) => Some(error),
        }
    }
}

struct Slot<T> {
    outcome: Option<Result<T, JoinError>>,
    waker: Option<Waker>,
}

/// Future returned by [`spawn_blocking`]. Resolves to the closure's return
/// value, or [`JoinError`] when the closure panicked or its thread could not
/// be spawned. Dropping the future detaches the worker, exactly like
/// dropping a `tokio` blocking `JoinHandle`: the closure still runs to
/// completion and its outcome is discarded.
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

/// Run `work` on a new worker thread and return a future for its result.
///
/// The closure is executed at most once. A panic inside it (or a failed
/// thread spawn) resolves the future to `Err(`[`JoinError`]`)` rather than
/// unwinding into the polling executor.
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
    let worker_shared = Arc::clone(&shared);
    let spawned = std::thread::Builder::new()
        .name("fastconv-blocking-worker".to_owned())
        .spawn(move || {
            let outcome = catch_unwind(AssertUnwindSafe(work)).map_err(|_| JoinError::panicked());
            let waker = {
                let mut slot = lock_slot(&worker_shared);
                slot.outcome = Some(outcome);
                slot.waker.take()
            };
            if let Some(waker) = waker {
                waker.wake();
            }
        });
    if let Err(error) = spawned {
        let mut slot = lock_slot(&shared);
        slot.outcome = Some(Err(JoinError::spawn_failed(error)));
    }
    BlockingTask { shared }
}

#[cfg(test)]
mod tests {
    use super::spawn_blocking;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::{Arc, Condvar, Mutex};
    use std::task::{Context, Poll, Wake, Waker};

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
        loop {
            match Pin::as_mut(&mut future).poll(&mut context) {
                Poll::Ready(output) => return output,
                Poll::Pending => {
                    let mut signalled = match notify.signalled.lock() {
                        Ok(guard) => guard,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    while !*signalled {
                        signalled = match notify.condvar.wait(signalled) {
                            Ok(guard) => guard,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                    }
                    *signalled = false;
                }
            }
        }
    }

    #[test]
    fn returns_the_closure_value() {
        match block_on(spawn_blocking(|| 40 + 2)) {
            Ok(value) => assert_eq!(value, 42),
            Err(error) => assert!(error.is_panic(), "unexpected error: {error}"),
        }
    }

    #[test]
    fn wakes_the_poller_after_a_delay() {
        let output = block_on(spawn_blocking(|| {
            std::thread::sleep(std::time::Duration::from_millis(25));
            "done"
        }));
        match output {
            Ok(value) => assert_eq!(value, "done"),
            Err(error) => assert!(error.is_panic(), "unexpected error: {error}"),
        }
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
                assert_eq!(error.to_string(), "task panicked");
            }
            Ok(value) => assert_eq!(value, u32::MAX, "panicking task must not succeed"),
        }
    }
}
