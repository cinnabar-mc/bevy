use alloc::sync::Arc;
use core::{marker::PhantomData, mem::DropGuard, panic::AssertUnwindSafe};
use std::{
    panic::{catch_unwind, resume_unwind},
    sync::{Mutex, PoisonError},
    thread::{self, ThreadId},
};

use crate::executor::Executor;
use async_task::Task;
use futures_lite::Future;

/// An executor that can only be ticked on the thread it was instantiated on. But
/// can spawn `Send` tasks from other threads.
///
/// # Example
/// ```
/// # use std::sync::{Arc, atomic::{AtomicI32, Ordering}};
/// use bevy_tasks::ThreadExecutor;
///
/// let thread_executor = ThreadExecutor::new();
/// let count = Arc::new(AtomicI32::new(0));
///
/// // create some owned values that can be moved into another thread
/// let count_clone = count.clone();
///
/// std::thread::scope(|scope| {
///     scope.spawn(|| {
///         // we cannot get the ticker from another thread
///         let not_thread_ticker = thread_executor.ticker();
///         assert!(not_thread_ticker.is_none());
///
///         // but we can spawn tasks from another thread
///         thread_executor.spawn(async move {
///             count_clone.fetch_add(1, Ordering::Relaxed);
///         }).detach();
///     });
/// });
///
/// // the tasks do not make progress unless the executor is manually ticked
/// assert_eq!(count.load(Ordering::Relaxed), 0);
///
/// // tick the ticker until task finishes
/// let thread_ticker = thread_executor.ticker().unwrap();
/// thread_ticker.try_tick();
/// assert_eq!(count.load(Ordering::Relaxed), 1);
/// ```
#[derive(Debug)]
pub struct ThreadExecutor<'task> {
    executor: Executor<'task>,
    thread_id: ThreadId,
}

impl<'task> Default for ThreadExecutor<'task> {
    fn default() -> Self {
        Self {
            executor: Executor::new(),
            thread_id: thread::current().id(),
        }
    }
}

impl<'task> ThreadExecutor<'task> {
    /// create a new [`ThreadExecutor`]
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawn a task on the thread executor
    pub fn spawn<T: Send + 'task>(
        &self,
        future: impl Future<Output = T> + Send + 'task,
    ) -> Task<T> {
        self.executor.spawn(future)
    }

    /// Runs a borrowed closure on the owner thread and returns its result or resumes its panic.
    ///
    /// Calls from the owner run inline. Other callers block until the owner ticks this executor.
    pub fn run_blocking<T: Send>(&self, f: impl FnOnce() -> T + Send) -> T {
        if self.ticker().is_some() {
            return f();
        }

        type Job<'a> = Arc<Mutex<Option<&'a mut (dyn FnMut() + Send)>>>;
        let mut result = None;
        let mut f = Some(f);
        let mut run = || result = Some(catch_unwind(AssertUnwindSafe(f.take().unwrap())));
        let job: Job<'_> = Arc::new(Mutex::new(Some(&mut run)));
        let guard = DropGuard::new(job.clone(), |job| {
            job.lock().unwrap_or_else(PoisonError::into_inner).take();
        });

        #[expect(
            unsafe_code,
            reason = "The guard bounds access to the borrowed closure."
        )]
        // SAFETY: The task holds the lock for the entire call. Before the borrowed stack
        // frame can go away, even if spawn or block_on unwinds, the guard takes that lock
        // and either revokes the pending call or waits for the running call to finish.
        let job: Job<'task> = unsafe { core::mem::transmute(job) };
        crate::block_on(self.spawn(async move {
            let mut slot = job.lock().unwrap();
            if let Some(run) = slot.take() {
                run();
            }
        }));
        drop(guard);
        match result.unwrap() {
            Ok(value) => value,
            Err(payload) => resume_unwind(payload),
        }
    }

    /// Gets the [`ThreadExecutorTicker`] for this executor.
    /// Use this to tick the executor.
    /// It only returns the ticker if it's on the thread the executor was created on
    /// and returns `None` otherwise.
    pub fn ticker<'ticker>(&'ticker self) -> Option<ThreadExecutorTicker<'task, 'ticker>> {
        if thread::current().id() == self.thread_id {
            return Some(ThreadExecutorTicker {
                executor: self,
                _marker: PhantomData,
            });
        }
        None
    }

    /// Returns true if `self` and `other`'s executor is same
    pub fn is_same(&self, other: &Self) -> bool {
        core::ptr::eq(self, other)
    }
}

/// Used to tick the [`ThreadExecutor`]. The executor does not
/// make progress unless it is manually ticked on the thread it was
/// created on.
#[derive(Debug)]
pub struct ThreadExecutorTicker<'task, 'ticker> {
    executor: &'ticker ThreadExecutor<'task>,
    // make type not send or sync
    _marker: PhantomData<*const ()>,
}

impl<'task, 'ticker> ThreadExecutorTicker<'task, 'ticker> {
    /// Tick the thread executor.
    pub async fn tick(&self) {
        self.executor.executor.tick().await;
    }

    /// Synchronously try to tick a task on the executor.
    /// Returns false if does not find a task to tick.
    pub fn try_tick(&self) -> bool {
        self.executor.executor.try_tick()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_blocking_borrows_the_callers_stack_and_forwards_panics() {
        let executor = ThreadExecutor::new();
        let owner = thread::current().id();
        let mut value = 0;
        thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let borrowed = executor.run_blocking(|| {
                    assert_eq!(thread::current().id(), owner);
                    executor.run_blocking(|| &mut value)
                });
                *borrowed += 1;
                let panic = catch_unwind(|| executor.run_blocking(|| panic!("owner panic")));
                assert_eq!(
                    panic.unwrap_err().downcast_ref::<&str>(),
                    Some(&"owner panic")
                );
            });
            let ticker = executor.ticker().unwrap();
            while !worker.is_finished() {
                if !ticker.try_tick() {
                    thread::yield_now();
                }
            }
        });
        assert_eq!(value, 1);
    }

    #[test]
    fn a_panicking_waker_cannot_leave_a_borrowed_call_queued() {
        use alloc::task::Wake;
        use core::{pin::pin, task::Context};

        struct PanicOnWake;
        impl Wake for PanicOnWake {
            fn wake(self: Arc<Self>) {
                panic!("interrupted spawn");
            }
        }

        let executor = ThreadExecutor::new();
        let ticker = executor.ticker().unwrap();
        let mut tick = pin!(ticker.tick());
        let waker = Arc::new(PanicOnWake).into();
        assert!(tick
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending());
        let mut called = false;
        thread::scope(|scope| {
            let worker = scope.spawn(|| executor.run_blocking(|| called = true));
            assert!(worker.join().is_err());
        });
        ticker.try_tick();
        assert!(!called);
    }

    #[test]
    fn test_ticker() {
        let executor = Arc::new(ThreadExecutor::new());
        let ticker = executor.ticker();
        assert!(ticker.is_some());

        thread::scope(|s| {
            s.spawn(|| {
                let ticker = executor.ticker();
                assert!(ticker.is_none());
            });
        });
    }
}
