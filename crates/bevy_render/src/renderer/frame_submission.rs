//! Submitting a frame's command buffers in the render frame tail.

use alloc::boxed::Box;
use bevy_ecs::{resource::Resource, world::World};
use bevy_platform::sync::{Arc, Mutex, PoisonError};
use wgpu::SubmissionIndex;

use super::{frame_tail::FrameCallbacks, FrameTailOnRenderThread, RenderFrameTail};

/// Opts the render world into submitting the render graph's command buffers in the
/// [`RenderFrameTail`], after the render app is handed back, so the next extraction overlaps
/// finishing and submitting them. Only the render thread submits them, when it runs the tail.
///
/// With this resource present, `RenderGraphSystems::Submit` finishes with the frame's command
/// buffers still on the CPU, and they reach the queue only in the tail, which overlaps the next
/// extraction on the main thread. An app that enables it must therefore guarantee that between
/// `RenderGraphSystems::Submit` and the tail nothing, whether a render system after `Submit`,
/// an extraction system on the main thread or another thread holding the
/// [`RenderQueue`](super::RenderQueue):
///
/// - submits command buffers to the queue directly, which would reach the queue before the
///   frame's own and could read resources the frame has not drawn yet; or
/// - issues a [`wgpu::Queue::write_buffer`], [`wgpu::Queue::write_buffer_with`] or
///   [`wgpu::Queue::write_texture`] into a resource the deferred frame uses, since a staged write
///   executes before the command buffers of the next submission and would land in this frame's
///   draw. Writes into resources the deferred frame does not use, such as ones allocated for
///   later frames, are unaffected.
///
/// Work that must follow the frame's submission, such as completion callbacks registered with
/// [`wgpu::Queue::on_submitted_work_done`] or [`wgpu::Buffer::map_async`] requests for buffers
/// the frame writes, goes through [`FrameSubmission::after_submit`]. An app that cannot meet this
/// contract does not enable the mode. Bevy never inserts this resource, and none of its built-in
/// systems use the queue in those places; frames with screenshots, GPU readbacks or render
/// diagnostics submit immediately, because those map buffers right after the submission.
///
/// The mode is fixed for a frame once its first submission is deferred: inserting or removing
/// this resource later in the frame takes effect from the next frame, so the frame's remaining
/// submissions cannot overtake the deferred ones.
#[derive(Resource, Default)]
pub struct SubmitInFrameTail;

#[derive(Default)]
struct FrameSubmissionState {
    /// Index of the latest waitable submission made in the frame tail, until taken.
    index: Option<SubmissionIndex>,
    /// Work waiting for a submission deferred into the frame tail; `None` while none is.
    after: Option<FrameCallbacks>,
    /// Counts deferred submissions, so only a frame's last one runs the waiting work.
    deferred: u64,
}

/// Shared state of the frame's submission made in the [`RenderFrameTail`]: its index and the
/// work that must follow it.
#[derive(Resource, Clone, Default)]
pub struct FrameSubmission(Arc<Mutex<FrameSubmissionState>>);

impl FrameSubmission {
    fn state(&self) -> bevy_platform::sync::MutexGuard<'_, FrameSubmissionState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `work` after every submission made so far, including one deferred into the frame
    /// tail: immediately when no submission is deferred, otherwise in the tail right after the
    /// frame's last deferred submission.
    pub fn after_submit(&self, work: impl FnOnce() + Send + 'static) {
        let mut state = self.state();
        match state.after.as_mut() {
            Some(after) => after.push(Box::new(work)),
            None => {
                drop(state);
                work();
            }
        }
    }

    /// Defers an external queue submission into the frame tail, keeping the frame in
    /// deferred mode and releasing waiting callbacks after its last submission.
    pub fn defer_submit(
        &self,
        tail: &RenderFrameTail,
        work: impl FnOnce() -> Option<SubmissionIndex> + Send + 'static,
    ) {
        let sequence = self.begin_deferred();
        let submission = self.clone();
        tail.defer(move || {
            let index = work();
            submission.finish_deferred(sequence, index);
        });
    }

    /// Whether a submission was deferred into the frame tail and the tail has not made it yet.
    pub(super) fn is_deferring(&self) -> bool {
        self.state().after.is_some()
    }

    /// Takes the latest waitable index from the frame tail since the previous call.
    pub fn take_index(&self) -> Option<SubmissionIndex> {
        self.state().index.take()
    }

    /// Marks a submission as deferred into the tail and returns its sequence number. Work passed
    /// to [`Self::after_submit`] from now on waits for it.
    pub(super) fn begin_deferred(&self) -> u64 {
        let mut state = self.state();
        state.after.get_or_insert_with(FrameCallbacks::new);
        state.deferred += 1;
        state.deferred
    }

    /// The last submit releases waiting work even when wgpu returns no waitable index.
    pub(super) fn finish_deferred(&self, sequence: u64, index: Option<SubmissionIndex>) {
        let after = {
            let mut state = self.state();
            if let Some(index) = index {
                state.index = Some(index);
            }
            if state.deferred == sequence {
                state.after.take()
            } else {
                None
            }
        };
        for work in after.into_iter().flatten() {
            work();
        }
    }
}

/// The frame tail and submission state to submit this frame with, when the render world opted in
/// with [`SubmitInFrameTail`], the render thread runs the tail, and nothing this frame maps
/// buffers right after the submission. Once a submission of this frame is deferred, every later
/// one is too, whatever changed since, so none of them reaches the queue ahead of it.
pub fn frame_tail_submission(world: &World) -> Option<(RenderFrameTail, FrameSubmission)> {
    let submission = world.get_resource::<FrameSubmission>()?;
    let tail = world.get_resource::<RenderFrameTail>()?;
    if !submission.is_deferring()
        && (!world.contains_resource::<SubmitInFrameTail>()
            || !world.contains_resource::<FrameTailOnRenderThread>()
            || world.contains_resource::<crate::diagnostic::internal::DiagnosticsRecorder>()
            || crate::view::screenshot::has_screenshot_commands(world)
            || crate::gpu_readback::has_readback_commands(world))
    {
        return None;
    }
    Some((tail.clone(), submission.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn index() -> Option<SubmissionIndex> {
        let (_device, queue) = wgpu::Device::noop(&Default::default());
        queue.submit([])
    }

    #[test]
    fn external_submission_defers_callbacks_and_publishes_its_index() {
        let tail = RenderFrameTail::default();
        let submission = FrameSubmission::default();
        let order = Arc::new(Mutex::new(Vec::new()));
        let submitted = order.clone();
        submission.defer_submit(&tail, move || {
            submitted.lock().unwrap().push("submit");
            index()
        });
        let after = order.clone();
        submission.after_submit(move || after.lock().unwrap().push("after"));
        assert!(submission.is_deferring());
        assert!(submission.take_index().is_none());
        assert!(order.lock().unwrap().is_empty());

        tail.run();
        assert_eq!(*order.lock().unwrap(), vec!["submit", "after"]);
        assert!(!submission.is_deferring());
        assert!(submission.take_index().is_some());
        assert!(submission.take_index().is_none());
    }

    #[test]
    fn a_submit_without_an_index_still_releases_waiting_work() {
        let submission = FrameSubmission::default();
        let sequence = submission.begin_deferred();
        let ran = Arc::new(Mutex::new(false));
        let flag = ran.clone();
        let reader = submission.clone();
        submission.after_submit(move || {
            assert!(reader.take_index().is_none());
            *flag.lock().unwrap() = true;
        });
        submission.finish_deferred(sequence, None);
        assert!(*ran.lock().unwrap());
        assert!(!submission.is_deferring());
    }

    #[test]
    fn work_waits_only_while_a_submission_is_deferred() {
        let submission = FrameSubmission::default();
        let order = Arc::new(Mutex::new(Vec::new()));
        let record = |value| {
            let order = order.clone();
            move || order.lock().unwrap().push(value)
        };
        submission.after_submit(record(0));
        let first = submission.begin_deferred();
        submission.after_submit(record(1));
        let second = submission.begin_deferred();
        submission.after_submit(record(2));
        assert_eq!(*order.lock().unwrap(), vec![0]);
        submission.finish_deferred(first, index());
        assert_eq!(
            *order.lock().unwrap(),
            vec![0],
            "a later deferred submission is pending"
        );
        submission.finish_deferred(second, index());
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2]);
        assert!(submission.take_index().is_some());
        assert!(submission.take_index().is_none());
        submission.after_submit(record(3));
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2, 3]);
    }

    /// Removing the opt-in after the graph deferred its submission takes effect from the next
    /// frame, so a later submission this frame is deferred too instead of overtaking it.
    #[test]
    fn the_submission_mode_is_fixed_once_the_frame_defers() {
        let mut world = World::new();
        world.init_resource::<SubmitInFrameTail>();
        world.insert_resource(FrameTailOnRenderThread);
        world.init_resource::<RenderFrameTail>();
        world.init_resource::<FrameSubmission>();

        let (_, submission) = frame_tail_submission(&world).expect("the frame defers");
        let sequence = submission.begin_deferred();
        // A system after the graph's submission turns the mode off.
        world.remove_resource::<SubmitInFrameTail>();
        assert!(
            frame_tail_submission(&world).is_some(),
            "a later submission this frame must defer as well"
        );

        submission.finish_deferred(sequence, index());
        assert!(
            frame_tail_submission(&world).is_none(),
            "the next frame submits immediately"
        );
    }
}
