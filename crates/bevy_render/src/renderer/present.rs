//! One outstanding Windows Vulkan present per swap chain.

use super::RenderQueue;
use bevy_window::RawHandleWrapper;
use std::{
    sync::{mpsc, Mutex, OnceLock, PoisonError},
    thread::{self, JoinHandle},
};

type Frame = (RenderQueue, wgpu::SurfaceTexture);

/// Both the ECS component and the deferred tail own this surface. In particular,
/// extraction may despawn the window before the tail even starts. Field drop order
/// joins the worker before destroying the surface, then releases the native window.
pub(crate) struct PresentSurface {
    worker: OnceLock<Option<Mutex<Worker<Frame>>>>,
    pub(crate) surface: wgpu::Surface<'static>,
    _window: RawHandleWrapper,
}

impl PresentSurface {
    /// Retains the handles used by create_surface_unsafe through the last present.
    pub(crate) fn new(surface: wgpu::Surface<'static>, window: &RawHandleWrapper) -> Self {
        Self {
            worker: OnceLock::new(),
            surface,
            _window: window.clone(),
        }
    }

    /// Waits before acquiring again or exposing the surface for configuration.
    pub(crate) fn wait_for_present(&self) {
        if let Some(Some(worker)) = self.worker.get() {
            worker
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .drain();
        }
    }

    /// Runs after the deferred submission and its callbacks. Keep the original
    /// texture (including its Reflex frame ID) and queue together. The next
    /// drawable cannot be acquired until Queue::present and its markers return.
    pub(crate) fn dispatch(&self, queue: RenderQueue, frame: wgpu::SurfaceTexture) {
        let worker = self.worker.get_or_init(|| {
            match Worker::new(|(queue, frame): Frame| {
                #[cfg(feature = "trace")]
                let _span = bevy_log::info_span!("present_swap_chain").entered();
                queue.present(frame);
            }) {
                Ok(worker) => Some(Mutex::new(worker)),
                Err(error) => {
                    bevy_log::warn!("Unable to start present thread, presenting inline: {error}");
                    None
                }
            }
        });
        if let Some(worker) = worker {
            worker
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .send((queue, frame));
        } else {
            queue.present(frame);
        }
    }
}

/// Bounded channels retain their storage. The completion is sent only after the
/// job has released its texture. Disconnection wakes a waiter on worker panic.
struct Worker<T> {
    jobs: Option<mpsc::SyncSender<T>>,
    finished: mpsc::Receiver<()>,
    thread: Option<JoinHandle<()>>,
    pending: bool,
}

impl<T: Send + 'static> Worker<T> {
    /// Starts a sleeping worker without holding a reference to its surface owner.
    fn new(run: impl Fn(T) + Send + 'static) -> std::io::Result<Self> {
        let (jobs, receiver) = mpsc::sync_channel(1);
        let (done, finished) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("Present thread".into())
            .spawn(move || {
                while let Ok(job) = receiver.recv() {
                    run(job);
                    if done.send(()).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            jobs: Some(jobs),
            finished,
            thread: Some(thread),
            pending: false,
        })
    }

    /// Bounds outstanding work to one frame, including the frame executing now.
    fn send(&mut self, job: T) {
        self.drain();
        self.jobs
            .as_ref()
            .unwrap()
            .send(job)
            .expect("present thread stopped");
        self.pending = true;
    }

    /// Returns immediately when this surface has no outstanding presentation.
    fn drain(&mut self) {
        if self.pending {
            self.finished.recv().expect("present thread stopped");
            self.pending = false;
        }
    }
}

impl<T> Drop for Worker<T> {
    fn drop(&mut self) {
        // Closing the sender still delivers a queued frame. Its one completion
        // fits in the empty return channel even if shutdown skips the next drain.
        drop(self.jobs.take());
        if let Err(payload) = self.thread.take().unwrap().join()
            && !thread::panicking()
        {
            std::panic::resume_unwind(payload);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_and_shutdown_finish_their_frames_in_order() {
        let (sent, received) = mpsc::channel();
        let mut worker = Worker::new(move |frame| sent.send(frame).unwrap()).unwrap();
        worker.send(1);
        worker.drain();
        assert_eq!(received.try_recv(), Ok(1));
        worker.send(2);
        worker.send(3);
        assert_eq!(received.try_recv(), Ok(2));
        drop(worker);
        assert_eq!(received.try_recv(), Ok(3));
    }
}
