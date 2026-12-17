//! In-tree `MPMC` channel replacing the direct `crossbeam-channel` dependency.
//!
//! Frame extraction sends decoded frames from one emitter to a worker pool
//! whose threads share a single receiver by reference, and reports worker
//! errors back over a second channel. That is the complete used surface:
//! bounded and unbounded `FIFO` channels with cloneable ends, disconnect
//! semantics that drain queued items before reporting the disconnect, and a
//! rendezvous mode for `bounded(0)`.
//!
//! Queueing is a mutex-protected growing ring buffer (`Vec<Option<T>>`) with
//! two condition variables, one signalling receivers and one signalling
//! senders, so a parked thread releases the lock while it waits. Senders and
//! receivers are reference-counted clones and `recv(&self)` serves many
//! consumers through one shared receiver. Production channels stay unbounded:
//! the frame pipeline's `PixelPool` byte budget bounds how many decoded frame
//! buffers can exist, so the channel itself needs no backlog cap.
#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Slots preallocated at construction (or one growth step) for a queue; the
/// logical capacity can be far larger, up to `usize::MAX`.
const INITIAL_SLOTS: usize = 1024;
/// One `Condvar::wait_timeout` never waits longer than this so an enormous
/// caller timeout cannot overflow the platform deadline; the receive loop
/// recomputes the remaining time from its own `Instant`.
const MAX_SINGLE_WAIT: Duration = Duration::from_secs(3600);

/// Creates a bounded channel holding at most `cap` queued items.
///
/// `cap == 0` creates a rendezvous channel: a send completes only once a
/// receiver takes that exact item. `cap == usize::MAX` is logically unbounded
/// and grows its storage on demand instead of preallocating `cap` slots.
#[must_use]
pub fn bounded<T>(cap: usize) -> (Sender<T>, Receiver<T>) {
    let shared = Arc::new(Shared {
        state: Mutex::new(State::new(cap)),
        can_recv: Condvar::new(),
        can_send: Condvar::new(),
    });
    (
        Sender {
            shared: Arc::clone(&shared),
        },
        Receiver { shared },
    )
}

/// Creates an unbounded channel whose sends never block on capacity.
#[must_use]
pub fn unbounded<T>() -> (Sender<T>, Receiver<T>) {
    bounded(usize::MAX)
}

/// Sending half of a channel. Clones share the same channel; receivers see a
/// disconnect once the last sender is dropped.
pub struct Sender<T> {
    shared: Arc<Shared<T>>,
}

/// Receiving half of a channel. [`Receiver::recv`] takes `&self`, so a pool of
/// workers can consume from one receiver without cloning or an outer lock.
pub struct Receiver<T> {
    shared: Arc<Shared<T>>,
}

impl<T> Clone for Sender<T> {
    fn clone(&self) -> Self {
        let mut state = lock(&self.shared);
        state.senders = state.senders.saturating_add(1);
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<T> Clone for Receiver<T> {
    fn clone(&self) -> Self {
        let mut state = lock(&self.shared);
        state.receivers = state.receivers.saturating_add(1);
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        let mut state = lock(&self.shared);
        state.senders = state.senders.saturating_sub(1);
        if state.senders == 0 {
            drop(state);
            self.shared.can_recv.notify_all();
        }
    }
}

impl<T> Drop for Receiver<T> {
    fn drop(&mut self) {
        let mut state = lock(&self.shared);
        state.receivers = state.receivers.saturating_sub(1);
        if state.receivers == 0 {
            drop(state);
            self.shared.can_send.notify_all();
        }
    }
}

impl<T> Sender<T> {
    /// Sends `msg`, blocking while a bounded channel is full.
    ///
    /// A rendezvous send returns only after a receiver took the item.
    ///
    /// # Errors
    ///
    /// Returns [`SendError`] with the message back when every receiver has
    /// been dropped.
    pub fn send(&self, msg: T) -> Result<(), SendError<T>> {
        let mut state = lock(&self.shared);
        if state.cap == 0 {
            if state.receivers == 0 {
                return Err(SendError(msg));
            }
            if state.offers.try_reserve(1).is_err() {
                return Err(SendError(msg));
            }
            let ticket = state.next_ticket;
            state.next_ticket = ticket.wrapping_add(1);
            state.offers.push_back((ticket, msg));
            drop(state);
            self.shared.can_recv.notify_one();
            let mut state = lock(&self.shared);
            loop {
                let queued = state.offers.iter().any(|(other, _)| *other == ticket);
                if !queued {
                    // A receiver took this exact item: the send completed.
                    return Ok(());
                }
                if state.receivers == 0 {
                    // The last receiver dropped before takeover: take the
                    // item back out of the offer queue and report it.
                    let position = state.offers.iter().position(|(other, _)| *other == ticket);
                    return match position.and_then(|index| state.offers.remove(index)) {
                        Some((_, item)) => Err(SendError(item)),
                        None => Ok(()),
                    };
                }
                state = wait_can_send(&self.shared, state);
            }
        }
        loop {
            if state.receivers == 0 {
                return Err(SendError(msg));
            }
            if state.len < state.cap {
                return match state.push(msg) {
                    Ok(()) => {
                        drop(state);
                        self.shared.can_recv.notify_one();
                        Ok(())
                    }
                    Err(item) => Err(SendError(item)),
                };
            }
            state = wait_can_send(&self.shared, state);
        }
    }

    /// Attempts to send without blocking.
    ///
    /// # Errors
    ///
    /// [`TrySendError::Full`] returns the message when a bounded channel has
    /// no room (a rendezvous channel has no parked receiver), and
    /// [`TrySendError::Disconnected`] when every receiver has been dropped.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "try_send is exercised by the in-module test suite; production frame extraction uses send/recv/try_recv only"
        )
    )]
    pub fn try_send(&self, msg: T) -> Result<(), TrySendError<T>> {
        let mut state = lock(&self.shared);
        if state.cap == 0 {
            // A parked receiver is committed to take exactly one offer, so a
            // new non-blocking offer needs one still unmatched.
            if state.waiting_receivers > state.offers.len() {
                if state.offers.try_reserve(1).is_err() {
                    return Err(TrySendError::Full(msg));
                }
                let ticket = state.next_ticket;
                state.next_ticket = ticket.wrapping_add(1);
                state.offers.push_back((ticket, msg));
                drop(state);
                self.shared.can_recv.notify_one();
                return Ok(());
            }
            return if state.receivers == 0 {
                Err(TrySendError::Disconnected(msg))
            } else {
                Err(TrySendError::Full(msg))
            };
        }
        // A full channel with no receivers left is disconnected, not full
        // (crossbeam parity): the disconnect is the more precise state.
        if state.receivers == 0 {
            return Err(TrySendError::Disconnected(msg));
        }
        if state.len < state.cap {
            return match state.push(msg) {
                Ok(()) => {
                    drop(state);
                    self.shared.can_recv.notify_one();
                    Ok(())
                }
                // Storage could not grow: report the item as not accepted.
                Err(item) => Err(TrySendError::Full(item)),
            };
        }
        Err(TrySendError::Full(msg))
    }
}

impl<T> Receiver<T> {
    /// Receives the next item, blocking while the channel is empty and at
    /// least one sender is alive. Queued items are drained before a
    /// disconnect is reported.
    ///
    /// # Errors
    ///
    /// Returns [`RecvError`] once the channel is empty and every sender has
    /// been dropped.
    pub fn recv(&self) -> Result<T, RecvError> {
        let mut state = lock(&self.shared);
        loop {
            let item = state.take_item();
            let rendezvous = state.cap == 0;
            if let Some(item) = item {
                drop(state);
                wake_senders(&self.shared, rendezvous);
                return Ok(item);
            }
            if state.senders == 0 {
                return Err(RecvError);
            }
            state = wait_can_recv(&self.shared, state);
        }
    }

    /// Attempts to receive without blocking.
    ///
    /// # Errors
    ///
    /// [`TryRecvError::Empty`] when the channel is empty but senders remain,
    /// [`TryRecvError::Disconnected`] when it is empty and every sender has
    /// been dropped. Queued items are returned first.
    pub fn try_recv(&self) -> Result<T, TryRecvError> {
        let mut state = lock(&self.shared);
        let item = state.take_item();
        let rendezvous = state.cap == 0;
        if let Some(item) = item {
            drop(state);
            wake_senders(&self.shared, rendezvous);
            return Ok(item);
        }
        if state.senders == 0 {
            Err(TryRecvError::Disconnected)
        } else {
            Err(TryRecvError::Empty)
        }
    }

    /// Receives the next item, waiting at most `timeout`.
    ///
    /// # Errors
    ///
    /// [`RecvTimeoutError::Timeout`] when the deadline passes with senders
    /// still alive, [`RecvTimeoutError::Disconnected`] when the channel is
    /// empty and every sender has been dropped (even before the deadline).
    /// Queued items are returned first.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "recv_timeout is exercised by the in-module test suite; production frame extraction uses send/recv/try_recv only"
        )
    )]
    pub fn recv_timeout(&self, timeout: Duration) -> Result<T, RecvTimeoutError> {
        let started = Instant::now();
        let mut state = lock(&self.shared);
        loop {
            let item = state.take_item();
            let rendezvous = state.cap == 0;
            if let Some(item) = item {
                drop(state);
                wake_senders(&self.shared, rendezvous);
                return Ok(item);
            }
            if state.senders == 0 {
                return Err(RecvTimeoutError::Disconnected);
            }
            let elapsed = started.elapsed();
            if elapsed >= timeout {
                return Err(RecvTimeoutError::Timeout);
            }
            let remaining = timeout.saturating_sub(elapsed).min(MAX_SINGLE_WAIT);
            state.waiting_receivers += 1;
            state = self
                .shared
                .can_recv
                .wait_timeout(state, remaining)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
            state.waiting_receivers -= 1;
        }
    }
}

/// Error returned by [`Sender::send`] when every receiver was dropped.
#[derive(Debug)]
pub struct SendError<T>(pub T);

impl<T> fmt::Display for SendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("sending on a disconnected channel")
    }
}

impl<T: fmt::Debug> Error for SendError<T> {}

/// Error returned by [`Sender::try_send`].
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "returned by the test-exercised try_send; production frame extraction never calls it"
    )
)]
#[derive(Debug)]
pub enum TrySendError<T> {
    /// The channel is full; carries the unsent message.
    Full(T),
    /// Every receiver was dropped; carries the unsent message.
    Disconnected(T),
}

impl<T> fmt::Display for TrySendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full(_) => f.write_str("sending on a full channel"),
            Self::Disconnected(_) => f.write_str("sending on a disconnected channel"),
        }
    }
}

impl<T: fmt::Debug> Error for TrySendError<T> {}

/// Error returned by [`Receiver::recv`] when the channel is empty and every
/// sender was dropped.
#[derive(Debug)]
pub struct RecvError;

impl fmt::Display for RecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("receiving on a disconnected channel")
    }
}

impl Error for RecvError {}

/// Error returned by [`Receiver::try_recv`].
#[derive(Debug)]
pub enum TryRecvError {
    /// The channel is empty but at least one sender is alive.
    Empty,
    /// The channel is empty and every sender was dropped.
    Disconnected,
}

impl fmt::Display for TryRecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("receiving on an empty channel"),
            Self::Disconnected => f.write_str("receiving on a disconnected channel"),
        }
    }
}

impl Error for TryRecvError {}

/// Error returned by [`Receiver::recv_timeout`].
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "returned by the test-exercised recv_timeout; production frame extraction never calls it"
    )
)]
#[derive(Debug)]
pub enum RecvTimeoutError {
    /// No item arrived before the deadline and senders are still alive.
    Timeout,
    /// The channel is empty and every sender was dropped.
    Disconnected,
}

impl fmt::Display for RecvTimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout => f.write_str("timed out waiting on a channel"),
            Self::Disconnected => f.write_str("receiving on a disconnected channel"),
        }
    }
}

impl Error for RecvTimeoutError {}

/// Mutex-protected channel state plus the two waiter condition variables.
struct Shared<T> {
    state: Mutex<State<T>>,
    /// Signals receivers when an item or a disconnect appears.
    can_recv: Condvar,
    /// Signals senders when a slot frees, a takeover completes, or the last
    /// receiver drops.
    can_send: Condvar,
}

/// Queue storage and endpoint bookkeeping, all guarded by [`Shared::state`].
struct State<T> {
    /// Ring storage for `cap >= 1`; `len` live items between `head` and
    /// `tail`. Grows from `min(cap, INITIAL_SLOTS)` up to `cap`.
    queue: Vec<Option<T>>,
    head: usize,
    tail: usize,
    len: usize,
    /// Logical capacity: the bound, `0` for rendezvous, `usize::MAX` for
    /// unbounded.
    cap: usize,
    senders: usize,
    receivers: usize,
    waiting_senders: usize,
    waiting_receivers: usize,
    /// Rendezvous offers (`cap == 0`), tagged so a sender can take exactly
    /// its own item back when the last receiver drops before takeover.
    offers: VecDeque<(u64, T)>,
    next_ticket: u64,
}

impl<T> State<T> {
    fn new(cap: usize) -> Self {
        let initial = cap.min(INITIAL_SLOTS);
        let mut queue = Vec::new();
        // A failed preallocation is not fatal: the first push grows the
        // queue on demand and reports failure through its `Result`.
        if initial > 0 && queue.try_reserve_exact(initial).is_ok() {
            queue.resize_with(initial, || None);
        }
        Self {
            queue,
            head: 0,
            tail: 0,
            len: 0,
            cap,
            senders: 1,
            receivers: 1,
            waiting_senders: 0,
            waiting_receivers: 0,
            offers: VecDeque::new(),
            next_ticket: 0,
        }
    }

    /// Pops the next queued item, ring or rendezvous offer.
    fn take_item(&mut self) -> Option<T> {
        if self.cap == 0 {
            return self.offers.pop_front().map(|(_, item)| item);
        }
        if self.len == 0 || self.queue.is_empty() {
            return None;
        }
        let item = self.queue.get_mut(self.head).and_then(Option::take)?;
        self.head = if self.head + 1 == self.queue.len() {
            0
        } else {
            self.head + 1
        };
        self.len -= 1;
        if self.len == 0 {
            self.head = 0;
            self.tail = 0;
        }
        Some(item)
    }

    /// Appends `item` to the ring, growing storage first when the ring is
    /// full. Returns the item back when storage cannot grow.
    fn push(&mut self, item: T) -> Result<(), T> {
        if self.len == self.queue.len() && self.grow().is_err() {
            return Err(item);
        }
        let Some(slot) = self.queue.get_mut(self.tail) else {
            return Err(item);
        };
        *slot = Some(item);
        self.tail = if self.tail + 1 == self.queue.len() {
            0
        } else {
            self.tail + 1
        };
        self.len += 1;
        Ok(())
    }

    /// Doubles the ring up to the logical cap and a representable allocation
    /// size, then linearizes the live window at index zero.
    fn grow(&mut self) -> Result<(), ()> {
        let current = self.queue.len();
        let target = current
            .saturating_mul(2)
            .max(1)
            .min(self.cap)
            .min(max_elements::<T>());
        if target <= current {
            return Err(());
        }
        if self.head != 0 {
            self.queue.rotate_left(self.head);
            self.head = 0;
            self.tail = if current == 0 { 0 } else { self.len % current };
        }
        self.queue
            .try_reserve_exact(target - current)
            .map_err(|_| ())?;
        self.queue.resize_with(target, || None);
        self.tail = self.len;
        Ok(())
    }
}

/// Largest ring length whose `Option<T>` storage stays within `isize::MAX`
/// bytes, the address-space limit `Vec` itself enforces.
const fn max_elements<T>() -> usize {
    let size = std::mem::size_of::<Option<T>>();
    if size == 0 {
        return usize::MAX;
    }
    isize::MAX.unsigned_abs() / size
}

fn lock<T>(shared: &Shared<T>) -> MutexGuard<'_, State<T>> {
    shared.state.lock().unwrap_or_else(PoisonError::into_inner)
}

fn wait_can_recv<'a, T>(
    shared: &'a Shared<T>,
    mut state: MutexGuard<'a, State<T>>,
) -> MutexGuard<'a, State<T>> {
    state.waiting_receivers += 1;
    state = shared
        .can_recv
        .wait(state)
        .unwrap_or_else(PoisonError::into_inner);
    state.waiting_receivers -= 1;
    state
}

fn wait_can_send<'a, T>(
    shared: &'a Shared<T>,
    mut state: MutexGuard<'a, State<T>>,
) -> MutexGuard<'a, State<T>> {
    state.waiting_senders += 1;
    state = shared
        .can_send
        .wait(state)
        .unwrap_or_else(PoisonError::into_inner);
    state.waiting_senders -= 1;
    state
}

/// Wakes senders after an item left the queue. A ring frees exactly one slot,
/// so one wake suffices; a rendezvous take lets the offer's owner finish and
/// the next sender offer, so every waiter re-checks.
fn wake_senders<T>(shared: &Shared<T>, rendezvous: bool) {
    if rendezvous {
        shared.can_send.notify_all();
    } else {
        shared.can_send.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MutexGuard, PoisonError, Receiver, RecvError, RecvTimeoutError, Sender, State,
        TryRecvError, TrySendError, bounded, unbounded,
    };
    use std::thread;
    use std::time::{Duration, Instant};

    const GUARD: Duration = Duration::from_secs(10);

    fn lock_state<T>(receiver: &Receiver<T>) -> MutexGuard<'_, State<T>> {
        receiver
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
        let start = Instant::now();
        while !condition() {
            assert!(start.elapsed() < GUARD, "timed out waiting for {what}");
            thread::yield_now();
        }
    }

    #[test]
    fn channel_ends_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Sender<u32>>();
        assert_send_sync::<Receiver<u32>>();
    }

    #[test]
    fn fifo_order_across_cloned_senders_and_receivers() {
        let (tx, rx) = unbounded::<u32>();
        let tx2 = tx.clone();
        let rx2 = rx.clone();
        for value in 0..50 {
            assert!(tx.send(value).is_ok());
        }
        for value in 50..100 {
            assert!(tx2.send(value).is_ok());
        }
        drop(tx);
        drop(tx2);
        let received: Vec<u32> = std::iter::from_fn(|| rx2.recv().ok()).collect();
        assert_eq!(received, (0..100).collect::<Vec<u32>>());
    }

    #[test]
    fn bounded_backpressure_blocks_send_and_preserves_order() {
        let (tx, rx) = bounded::<u32>(2);
        assert!(tx.send(1).is_ok());
        assert!(tx.send(2).is_ok());
        assert!(matches!(tx.try_send(3), Err(TrySendError::Full(3))));
        thread::scope(|scope| {
            let sender = scope.spawn(|| tx.send(3));
            assert_eq!(rx.recv().ok(), Some(1));
            assert_eq!(rx.recv().ok(), Some(2));
            assert!(matches!(sender.join(), Ok(Ok(()))));
        });
        assert_eq!(rx.recv().ok(), Some(3));
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));
    }

    #[test]
    fn sender_drop_drains_then_disconnects_and_wakes_parked_receiver() {
        let (tx, rx) = unbounded::<u32>();
        assert!(tx.send(7).is_ok());
        assert!(tx.send(8).is_ok());
        drop(tx);
        assert_eq!(rx.try_recv().ok(), Some(7));
        assert_eq!(rx.recv().ok(), Some(8));
        assert!(matches!(rx.recv(), Err(RecvError)));
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Disconnected)));

        let (tx, rx) = unbounded::<u32>();
        thread::scope(|scope| {
            let receiver = scope.spawn(|| rx.recv_timeout(GUARD));
            wait_until("receiver parked", || lock_state(&rx).waiting_receivers == 1);
            drop(tx);
            assert!(matches!(
                receiver.join(),
                Ok(Err(RecvTimeoutError::Disconnected))
            ));
        });
    }

    #[test]
    fn receiver_drop_returns_item_and_wakes_blocked_sender() {
        let (tx, rx) = unbounded::<u32>();
        drop(rx);
        assert!(matches!(tx.send(5), Err(super::SendError(5))));
        assert!(matches!(tx.try_send(6), Err(TrySendError::Disconnected(6))));

        let (tx, rx) = bounded::<u32>(1);
        assert!(tx.send(1).is_ok());
        thread::scope(|scope| {
            let sender = scope.spawn(|| tx.send(2));
            wait_until("sender parked", || lock_state(&rx).waiting_senders == 1);
            drop(rx);
            assert!(matches!(sender.join(), Ok(Err(super::SendError(2)))));
        });
    }

    #[test]
    fn parked_rendezvous_sender_gets_item_back() {
        let (tx, rx) = bounded::<u32>(0);
        thread::scope(|scope| {
            let blocked = scope.spawn(|| tx.send(5));
            wait_until("rendezvous sender parked", || {
                lock_state(&rx).waiting_senders == 1
            });
            drop(rx);
            assert!(matches!(blocked.join(), Ok(Err(super::SendError(5)))));
        });
    }

    #[test]
    fn try_recv_distinguishes_empty_disconnected_and_drained() {
        let (tx, rx) = unbounded::<u32>();
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));
        assert!(tx.send(9).is_ok());
        drop(tx);
        assert_eq!(rx.try_recv().ok(), Some(9));
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Disconnected)));

        // Rendezvous: an offer already queued by a sender is drained first.
        let (tx, rx) = bounded::<u32>(0);
        thread::scope(|scope| {
            let sender = scope.spawn(|| tx.send(11));
            wait_until("sender offered", || !lock_state(&rx).offers.is_empty());
            assert_eq!(rx.try_recv().ok(), Some(11));
            assert!(matches!(sender.join(), Ok(Ok(()))));
        });
        drop(tx);
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Disconnected)));
    }

    #[test]
    fn recv_timeout_returns_item_times_out_or_disconnects_promptly() {
        let (tx, rx) = unbounded::<u32>();
        assert!(tx.send(3).is_ok());
        assert_eq!(rx.recv_timeout(GUARD).ok(), Some(3));

        let timeout = Duration::from_millis(30);
        let start = Instant::now();
        assert!(matches!(
            rx.recv_timeout(timeout),
            Err(RecvTimeoutError::Timeout)
        ));
        assert!(start.elapsed() >= timeout);

        thread::scope(|scope| {
            let receiver = scope.spawn(|| rx.recv_timeout(GUARD));
            wait_until("receiver parked", || lock_state(&rx).waiting_receivers == 1);
            drop(tx);
            assert!(matches!(
                receiver.join(),
                Ok(Err(RecvTimeoutError::Disconnected))
            ));
        });
    }

    #[test]
    fn recv_timeout_zero_duration_checks_for_an_item_first() {
        let (tx, rx) = unbounded::<u32>();
        assert!(matches!(
            rx.recv_timeout(Duration::ZERO),
            Err(RecvTimeoutError::Timeout)
        ));
        assert!(tx.send(4).is_ok());
        // An available item wins over an already-expired deadline.
        assert_eq!(rx.recv_timeout(Duration::ZERO).ok(), Some(4));
    }

    #[test]
    fn rendezvous_ping_pong_preserves_order() {
        const COUNT: u32 = 1_000;
        let (request_tx, request_rx) = bounded::<u32>(0);
        let (reply_tx, reply_rx) = bounded::<u32>(0);
        thread::scope(|scope| {
            let echo = scope.spawn(|| -> Result<(), RecvTimeoutError> {
                for _ in 0..COUNT {
                    let value = request_rx.recv_timeout(GUARD)?;
                    reply_tx
                        .send(value)
                        .map_err(|_| RecvTimeoutError::Disconnected)?;
                }
                Ok(())
            });
            for value in 0..COUNT {
                assert!(request_tx.send(value).is_ok());
                assert_eq!(reply_rx.recv_timeout(GUARD).ok(), Some(value));
            }
            assert!(matches!(echo.join(), Ok(Ok(()))));
        });
    }

    #[test]
    fn rendezvous_try_send_needs_a_parked_receiver() {
        let (tx, rx) = bounded::<u32>(0);
        assert!(matches!(tx.try_send(1), Err(TrySendError::Full(1))));
        thread::scope(|scope| {
            let receiver = scope.spawn(|| rx.recv_timeout(GUARD));
            wait_until("receiver parked", || lock_state(&rx).waiting_receivers == 1);
            assert!(tx.try_send(2).is_ok());
            assert_eq!(receiver.join().ok().and_then(Result::ok), Some(2));
        });
    }

    #[test]
    fn huge_and_tiny_bounded_capacities_stay_lazy() {
        let (tx, rx) = bounded::<u32>(usize::MAX);
        assert!(lock_state(&rx).queue.len() <= 1024);
        for value in 0..16 {
            assert!(tx.send(value).is_ok());
        }
        drop(tx);
        for value in 0..16 {
            assert_eq!(rx.recv().ok(), Some(value));
        }
        assert!(rx.recv().is_err());

        let (_tx, rx) = unbounded::<u32>();
        assert!(lock_state(&rx).queue.len() <= 1024);

        // Mirrors the frames tests: a one-slot channel ferries one outcome.
        let (done_tx, done_rx) = bounded::<u32>(1);
        assert!(done_tx.send(5).is_ok());
        assert!(matches!(done_tx.try_send(6), Err(TrySendError::Full(6))));
        assert_eq!(done_rx.recv_timeout(GUARD).ok(), Some(5));
    }

    #[test]
    fn mpmc_stress_preserves_every_item_exactly_once() {
        const PRODUCERS: u64 = 4;
        const PER_PRODUCER: u64 = 5_000;
        const CONSUMERS: usize = 4;
        let (tx, rx) = unbounded::<u64>();
        thread::scope(|scope| {
            let mut consumers = Vec::with_capacity(CONSUMERS);
            for _ in 0..CONSUMERS {
                let rx = rx.clone();
                consumers.push(scope.spawn(move || {
                    let mut seen = Vec::new();
                    while let Ok(value) = rx.recv() {
                        seen.push(value);
                    }
                    seen
                }));
            }
            for producer in 0..PRODUCERS {
                let tx = tx.clone();
                scope.spawn(move || {
                    for index in 0..PER_PRODUCER {
                        assert!(tx.send(producer * PER_PRODUCER + index).is_ok());
                    }
                });
            }
            drop(tx);
            let mut all = Vec::new();
            for consumer in consumers {
                all.extend(consumer.join().ok().unwrap_or_default());
            }
            all.sort_unstable();
            assert_eq!(all, (0..PRODUCERS * PER_PRODUCER).collect::<Vec<_>>());
        });
    }

    #[test]
    fn bounded_mpmc_stress_with_more_producers_than_consumers() {
        const PRODUCERS: u64 = 6;
        const PER_PRODUCER: u64 = 2_000;
        const CONSUMERS: usize = 2;
        let (tx, rx) = bounded::<u64>(8);
        thread::scope(|scope| {
            let mut consumers = Vec::with_capacity(CONSUMERS);
            for _ in 0..CONSUMERS {
                let rx = rx.clone();
                consumers.push(scope.spawn(move || {
                    let mut seen = Vec::new();
                    while let Ok(value) = rx.recv() {
                        seen.push(value);
                    }
                    seen
                }));
            }
            for producer in 0..PRODUCERS {
                let tx = tx.clone();
                scope.spawn(move || {
                    for index in 0..PER_PRODUCER {
                        assert!(tx.send(producer * PER_PRODUCER + index).is_ok());
                    }
                });
            }
            drop(tx);
            let mut all = Vec::new();
            for consumer in consumers {
                all.extend(consumer.join().ok().unwrap_or_default());
            }
            all.sort_unstable();
            assert_eq!(all, (0..PRODUCERS * PER_PRODUCER).collect::<Vec<_>>());
        });
    }

    #[test]
    fn receivers_dropped_mid_stream_terminate_producers_without_loss() {
        const PRODUCERS: u64 = 4;
        const PER_PRODUCER: u64 = 10_000;
        let (tx, rx) = bounded::<u64>(8);
        thread::scope(|scope| {
            let producers: Vec<_> = (0..PRODUCERS)
                .map(|producer| {
                    let tx = tx.clone();
                    scope.spawn(move || {
                        let mut accepted = 0_u64;
                        let mut disconnected = false;
                        for index in 0..PER_PRODUCER {
                            if tx.send(producer * PER_PRODUCER + index).is_err() {
                                disconnected = true;
                                break;
                            }
                            accepted += 1;
                        }
                        (accepted, disconnected)
                    })
                })
                .collect();
            let mut taken = Vec::new();
            for _ in 0..100 {
                match rx.recv() {
                    Ok(value) => taken.push(value),
                    Err(_) => break,
                }
            }
            drop(rx);
            let mut accepted = 0_u64;
            for producer in producers {
                let (count, disconnected) = producer.join().ok().unwrap_or((0, false));
                assert!(disconnected, "producer must observe the receiver drop");
                accepted += count;
            }
            taken.sort_unstable();
            let unique = taken.len();
            taken.dedup();
            assert_eq!(taken.len(), unique, "an item was taken twice");
            assert_eq!(taken.len(), 100);
            assert!(accepted >= 100);
        });
    }
}
