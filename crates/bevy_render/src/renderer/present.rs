//! One outstanding Windows Vulkan present per swap chain.

use super::RenderQueue;
use bevy_window::RawHandleWrapper;
use std::{
    sync::{mpsc, Mutex, OnceLock, PoisonError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

type Frame = (RenderQueue, wgpu::SurfaceTexture);

/// Polls briefly after activity, then sleeps until delivery or disconnection.
fn receive<T>(receiver: &mpsc::Receiver<T>, active_since: Instant) -> Result<T, mpsc::RecvError> {
    while active_since.elapsed() < Duration::from_micros(50) {
        match receiver.try_recv() {
            Ok(value) => return Ok(value),
            Err(mpsc::TryRecvError::Disconnected) => return Err(mpsc::RecvError),
            Err(mpsc::TryRecvError::Empty) => std::hint::spin_loop(),
        }
    }
    receiver.recv()
}

/// Raises only the calling worker's scheduling priority when Windows permits it.
#[cfg(windows)]
fn raise_present_priority() {
    const THREAD_PRIORITY_HIGHEST: i32 = 2;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut core::ffi::c_void;
        fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
    }
    // SAFETY: The pseudo-handle is used on the calling thread and needs no close.
    if unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) } == 0 {
        bevy_log::warn!(
            "Unable to raise present priority: {}",
            std::io::Error::last_os_error()
        );
    }
}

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
    pending: Option<Instant>,
}

impl<T: Send + 'static> Worker<T> {
    /// Starts a sleeping worker without holding a reference to its surface owner.
    fn new(run: impl Fn(T) + Send + 'static) -> std::io::Result<Self> {
        let (jobs, receiver) = mpsc::sync_channel(1);
        let (done, finished) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("Present thread".into())
            .spawn(move || {
                #[cfg(windows)]
                raise_present_priority();
                let mut next = receiver.recv();
                while let Ok(job) = next {
                    run(job);
                    if done.send(()).is_err() {
                        break;
                    }
                    next = receive(&receiver, Instant::now());
                }
            })?;
        Ok(Self {
            jobs: Some(jobs),
            finished,
            thread: Some(thread),
            pending: None,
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
        self.pending = Some(Instant::now());
    }

    /// Returns immediately when this surface has no outstanding presentation.
    fn drain(&mut self) {
        if let Some(submitted) = self.pending {
            receive(&self.finished, submitted).expect("present thread stopped");
            self.pending = None;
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
    fn receive_delivers_queued_frame_before_reporting_shutdown() {
        let (sender, receiver) = mpsc::sync_channel(1);
        sender.send(7).unwrap();
        drop(sender);
        let active = Instant::now();
        assert_eq!(receive(&receiver, active), Ok(7));
        assert_eq!(receive(&receiver, active), Err(mpsc::RecvError));
    }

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
