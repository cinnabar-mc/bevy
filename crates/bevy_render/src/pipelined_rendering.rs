use core::panic::AssertUnwindSafe;
use std::panic::{catch_unwind, resume_unwind};

use alloc::sync::Arc;
use async_channel::{Receiver, Sender, TryRecvError, TrySendError};
use bevy_platform::{cell::SyncCell, time::Instant};
use core::{
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::Duration,
};

use bevy_app::{App, AppExit, Plugin, SubApp};
use bevy_derive::AppLabel;
use bevy_ecs::{
    resource::Resource,
    schedule::MainThreadExecutor,
    world::{Mut, World},
};
use bevy_tasks::ComputeTaskPool;

use crate::RenderApp;

/// A Label for the sub app that runs the parts of pipelined rendering that need to run on the main thread.
///
/// The Main schedule of this app can be used to run logic after the render schedule starts, but
/// before I/O processing. This can be useful for something like frame pacing.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, AppLabel, Default)]
pub struct RenderExtractApp;

/// Channels used by the main app to send and receive the render app.
#[derive(Resource)]
pub struct RenderAppChannels {
    app_to_render_sender: Sender<SubApp>,
    render_to_app_receiver: Receiver<SubApp>,
    render_app_in_render_thread: bool,
    /// Keeps the app here if a receive is cancelled while waiting for the frame tail.
    pending_app: SyncCell<Option<Box<SubApp>>>,
    /// Pumped during shutdown so the render app's main-thread tasks can finish.
    main_thread_executor: MainThreadExecutor,
    /// Shared with the render thread: when its current update started and how long updates take.
    progress: Arc<RenderProgress>,
    /// How long the main thread may poll for a render app that is about to come back.
    spin_budget: Duration,
}

/// The render thread's progress, which the main thread reads to predict when the render app
/// comes back.
#[derive(Debug)]
struct RenderProgress {
    base: Instant,
    /// Held from before handoff through frame-tail dispatch, even while extraction runs.
    tail: async_lock::Mutex<()>,
    /// Nanoseconds after `base` at which the current render update started; 0 while the render
    /// thread holds no render app.
    started: AtomicU64,
    /// Running average of the time from the start of an update to the render app being sent back,
    /// in nanoseconds; 0 until the first update.
    average: AtomicU64,
    /// True while the main thread is waiting for the render app or shutting down.
    main_waiting: AtomicBool,
}

impl RenderProgress {
    fn new() -> Self {
        Self {
            base: Instant::now(),
            tail: async_lock::Mutex::new(()),
            started: AtomicU64::new(0),
            average: AtomicU64::new(0),
            main_waiting: AtomicBool::new(false),
        }
    }

    fn now(&self) -> u64 {
        // Never 0, which marks "no update running".
        (self.base.elapsed().as_nanos() as u64).max(1)
    }

    /// The render thread starts an update.
    fn begin(&self) {
        self.started.store(self.now(), Ordering::Relaxed);
    }

    /// The render thread has sent the render app back.
    fn end(&self) {
        let started = self.started.swap(0, Ordering::Relaxed);
        if started == 0 {
            return;
        }
        let took = self.now().saturating_sub(started);
        let average = self.average.load(Ordering::Relaxed);
        let average = if average == 0 {
            took
        } else {
            average - average / 8 + took / 8
        };
        self.average.store(average, Ordering::Relaxed);
    }

    /// How long until the running update is expected to send the render app back, if one is
    /// running and the render thread has finished one before.
    fn due_in(&self) -> Option<Duration> {
        let started = self.started.load(Ordering::Relaxed);
        let average = self.average.load(Ordering::Relaxed);
        if started == 0 || average == 0 {
            return None;
        }
        Some(Duration::from_nanos(
            (started + average).saturating_sub(self.now()),
        ))
    }
}

/// How long the main thread polls for a render app that is due back: enough to cover the usual
/// spread of a render update's end, and zero where polling would take a hardware thread the render
/// thread or the task pools need.
fn main_spin_budget(hardware_threads: usize) -> Duration {
    if hardware_threads >= 4 {
        Duration::from_micros(20)
    } else {
        Duration::ZERO
    }
}

impl RenderAppChannels {
    /// Create a `RenderAppChannels` from a [`async_channel::Receiver`] and [`async_channel::Sender`].
    ///
    /// `main_thread_executor` must be the [`MainThreadExecutor`] shared with the render world.
    /// It is pumped during shutdown so the final render update can complete.
    pub fn new(
        app_to_render_sender: Sender<SubApp>,
        render_to_app_receiver: Receiver<SubApp>,
        main_thread_executor: MainThreadExecutor,
    ) -> Self {
        Self {
            app_to_render_sender,
            render_to_app_receiver,
            render_app_in_render_thread: false,
            pending_app: SyncCell::new(None),
            main_thread_executor,
            progress: Arc::new(RenderProgress::new()),
            spin_budget: main_spin_budget(
                std::thread::available_parallelism().map_or(1, core::num::NonZero::get),
            ),
        }
    }

    /// Send the `render_app` to the rendering thread.
    ///
    /// Returns `false` when the render thread is gone, for example after a panic in its frame tail
    /// while the main app was extracting. The render app is then dropped on this thread, where its
    /// non-send data was initialized.
    pub fn send_blocking(&mut self, render_app: SubApp) -> bool {
        let sent = send_app(&self.app_to_render_sender, render_app);
        self.render_app_in_render_thread |= sent;
        sent
    }

    /// Polls for the render app when the render thread is predicted to send it back within the
    /// spin budget, so the main thread does not have to block and be woken for it. Returns `None`
    /// when it is not due that soon, does not arrive within the budget, or the render thread is
    /// gone. Extraction then waits for the handoff.
    fn try_recv_soon(&mut self) -> Option<SubApp> {
        let due = self.progress.due_in()?;
        if self.spin_budget.is_zero() || due > self.spin_budget {
            return None;
        }
        let deadline = Instant::now() + self.spin_budget;
        loop {
            match self.render_to_app_receiver.try_recv() {
                Ok(render_app) => {
                    self.render_app_in_render_thread = false;
                    return Some(render_app);
                }
                Err(TryRecvError::Closed) => return None,
                Err(TryRecvError::Empty) if Instant::now() >= deadline => return None,
                Err(TryRecvError::Empty) => {
                    for _ in 0..64 {
                        core::hint::spin_loop();
                    }
                }
            }
        }
    }

    /// Receives the render app and waits for its frame tail so shutdown can retire window surfaces.
    /// Returns `None` if the render thread disconnected before handoff.
    pub async fn recv(&mut self) -> Option<SubApp> {
        let _waiting = WaitingGuard::enter(self.progress.clone());
        if self.pending_app.get().is_none() {
            let render_app = self.recv_for_extraction().await?;
            if self.progress.tail.try_lock().is_some() {
                return Some(Self::finish_present(render_app));
            }
            *self.pending_app.get() = Some(Box::new(render_app));
        }
        drop(self.progress.tail.lock().await);
        self.pending_app
            .get()
            .take()
            .map(|app| Self::finish_present(*app))
    }

    /// Shutdown receives the app after tail dispatch. Include disabled windows
    /// whose last present may have no subsequent acquisition to wait for it.
    fn finish_present(app: SubApp) -> SubApp {
        #[cfg(target_os = "windows")]
        for entity in app.world().iter_entities() {
            if let Some(data) = entity.get::<crate::view::SurfaceData>() {
                data.wait_for_present();
            }
        }
        app
    }

    /// Extraction needs the world back but can overlap the previous frame's presentation.
    async fn recv_for_extraction(&mut self) -> Option<SubApp> {
        let render_app = self.render_to_app_receiver.recv().await.ok()?;
        self.render_app_in_render_thread = false;
        Some(render_app)
    }

    /// Takes the returned render app without waiting for its frame tail.
    ///
    /// Returns `None` both when the render app is still in the render thread and when the
    /// render thread is gone; [`Self::recv`] tells the two apart.
    pub fn try_recv(&mut self) -> Option<SubApp> {
        if let Some(app) = self.pending_app.get().take() {
            return Some(*app);
        }
        let render_app = self.render_to_app_receiver.try_recv().ok()?;
        self.render_app_in_render_thread = false;
        Some(render_app)
    }
}

impl Drop for RenderAppChannels {
    fn drop(&mut self) {
        self.progress.main_waiting.store(true, Ordering::Release);
        let wait = self.render_app_in_render_thread || self.progress.tail.try_lock().is_none();
        if wait || self.pending_app.get().is_some() {
            // The render world's non-send data was initialized on the main thread,
            // so wait for the render app to return and drop it here.
            //
            // A blocking receive would deadlock if the final render update has queued
            // main-thread tasks. Pump their executor while waiting, as renderer_extract does.
            let result = catch_unwind(AssertUnwindSafe(|| {
                let _pending_app = self.pending_app.get().take();
                if !wait {
                    return;
                }
                ComputeTaskPool::get().scope_with_executor(
                    true,
                    Some(&self.main_thread_executor.0),
                    |scope| {
                        scope.spawn(async {
                            let app = if self.render_app_in_render_thread {
                                self.render_to_app_receiver.recv().await.ok()
                            } else {
                                None
                            };
                            // The app can already be back while its last present is outstanding.
                            drop(self.progress.tail.lock().await);
                            app
                        });
                    },
                );
            }));

            if let Err(payload) = result {
                if std::thread::panicking() {
                    // The scope and the recovered render app's destructors can panic.
                    // Preserve an existing panic instead of aborting with a double panic.
                    // Even dropping the new panic's payload could panic again.
                    core::mem::forget(payload);
                } else {
                    resume_unwind(payload);
                }
            }
        }
    }
}

/// The [`PipelinedRenderingPlugin`] can be added to your application to enable pipelined rendering.
///
/// This moves rendering into a different thread, so that the Nth frame's rendering can
/// be run at the same time as the N + 1 frame's simulation.
///
/// ```text
/// |--------------------|--------------------|--------------------|--------------------|
/// | simulation thread  | frame 1 simulation | frame 2 simulation | frame 3 simulation |
/// |--------------------|--------------------|--------------------|--------------------|
/// | rendering thread   |                    | frame 1 rendering  | frame 2 rendering  |
/// |--------------------|--------------------|--------------------|--------------------|
/// ```
///
/// The plugin is dependent on the [`RenderApp`] added by [`crate::RenderPlugin`] and so must
/// be added after that plugin. If it is not added after, the plugin will do nothing.
///
/// A single frame of execution looks something like below
///
/// ```text
/// |---------------------------------------------------------------------------|
/// |      |         | RenderExtractApp schedule | winit events | main schedule |
/// | sync | extract |----------------------------------------------------------|
/// |      |         | extract commands | rendering schedule                    |
/// |---------------------------------------------------------------------------|
/// ```
///
/// - `sync` is the step where the entity-entity mapping between the main and render world is updated.
///   This is run on the main app's thread. For more information checkout [`SyncWorldPlugin`].
/// - `extract` is the step where data is copied from the main world to the render world.
///   This is run on the main app's thread.
/// - On the render thread, we first apply the `extract commands`. This is not run during extract, so the
///   main schedule can start sooner.
/// - Then the `rendering schedule` is run. See [`RenderSystems`](crate::RenderSystems) for the standard steps in this process.
/// - In parallel to the rendering thread the [`RenderExtractApp`] schedule runs. By
///   default, this schedule is empty. But it is useful if you need something to run before I/O processing.
/// - Next all the `winit events` are processed.
/// - And finally the `main app schedule` is run.
/// - Once both the `main app schedule` and the `render schedule` are finished running, `extract` is run again.
///
/// [`SyncWorldPlugin`]: bevy_extract::sync_world::SyncWorldPlugin
#[derive(Default)]
pub struct PipelinedRenderingPlugin;

impl Plugin for PipelinedRenderingPlugin {
    fn build(&self, app: &mut App) {
        // Don't add RenderExtractApp if RenderApp isn't initialized.
        if app.get_sub_app(RenderApp).is_none() {
            return;
        }
        app.insert_resource(MainThreadExecutor::new());

        let mut sub_app = SubApp::new();
        sub_app.set_extract(renderer_extract);
        app.insert_sub_app(RenderExtractApp, sub_app);
    }

    // Sets up the render thread and inserts resources into the main app used for controlling the render thread.
    fn cleanup(&self, app: &mut App) {
        // skip setting up when headless
        if app.get_sub_app(RenderExtractApp).is_none() {
            return;
        }

        let (app_to_render_sender, app_to_render_receiver) = async_channel::bounded::<SubApp>(1);
        let (render_to_app_sender, render_to_app_receiver) = async_channel::bounded::<SubApp>(1);

        let mut render_app = app
            .remove_sub_app(RenderApp)
            .expect("Unable to get RenderApp. Another plugin may have removed the RenderApp before PipelinedRenderingPlugin");

        render_app
            .world_mut()
            .insert_resource(FastRenderFrame(false));
        // clone main thread executor to render world
        let executor = app.world().resource::<MainThreadExecutor>().clone();
        render_app.world_mut().insert_resource(executor.clone());
        render_app
            .world_mut()
            .insert_resource(crate::renderer::FrameTailOnRenderThread);

        render_to_app_sender.send_blocking(render_app).unwrap();

        let channels =
            RenderAppChannels::new(app_to_render_sender, render_to_app_receiver, executor);
        let progress = channels.progress.clone();
        app.insert_resource(channels);

        std::thread::Builder::new()
            .name("Render thread".into())
            .spawn(move || {
                #[cfg(feature = "trace")]
                let _span = bevy_log::info_span!("render thread").entered();

                let compute_task_pool = ComputeTaskPool::get();
                let spin = render_app_spin(
                    std::thread::available_parallelism().map_or(1, core::num::NonZero::get),
                );
                loop {
                    // Take a render app that is already waiting without a scope. Otherwise run a
                    // scope here to allow main world to use this thread while it's waiting for
                    // the render app. The receive runs on this thread's scope executor, so
                    // waiting does not wake a pool worker just to poll the channel.
                    // Poll briefly first: the main app usually sends the app back within tens of
                    // microseconds, and blocking would add a wake-up on each side of the serial
                    // hand-off.
                    let sent_app = match spin_recv(&app_to_render_receiver, spin) {
                        Some(render_app) => Some(Ok(render_app)),
                        None => compute_task_pool
                            .scope(|s| {
                                s.spawn_on_scope(async { app_to_render_receiver.recv().await });
                            })
                            .pop(),
                    };
                    let Some(Ok(render_app)) = sent_app else {
                        break;
                    };

                    if !update_and_return(render_app, &render_to_app_sender, &progress) {
                        break;
                    }
                }

                bevy_log::debug!("exiting pipelined rendering thread");
            })
            .expect("Failed to create render thread");
    }
}

/// How long the render thread polls for the next render app before it blocks on the channel: long
/// enough to cover the main app's usual extraction, and zero where the poll would take a hardware
/// thread the main app or its task pool needs.
fn render_app_spin(hardware_threads: usize) -> Duration {
    if hardware_threads >= 4 {
        Duration::from_micros(50)
    } else {
        Duration::ZERO
    }
}

/// Takes the next render app if it arrives within `budget`, or `None` so the caller blocks for it.
/// A closed channel also returns `None`; the blocking receive then reports it.
fn spin_recv(receiver: &Receiver<SubApp>, budget: Duration) -> Option<SubApp> {
    let start = Instant::now();
    loop {
        match receiver.try_recv() {
            Ok(render_app) => return Some(render_app),
            Err(TryRecvError::Closed) => return None,
            Err(TryRecvError::Empty) if start.elapsed() >= budget => return None,
            Err(TryRecvError::Empty) => {
                for _ in 0..64 {
                    core::hint::spin_loop();
                }
            }
        }
    }
}

/// Transfer the single in-flight app without constructing a blocking send future
/// when the receiving slot is already available.
fn send_app(sender: &Sender<SubApp>, app: SubApp) -> bool {
    match sender.try_send(app) {
        Ok(()) => true,
        Err(TrySendError::Closed(_)) => false,
        Err(TrySendError::Full(app)) => sender.send_blocking(app).is_ok(),
    }
}

/// Maximum autonomous replay frames the render thread may run before returning the render app.
const MAX_AUTONOMOUS_FRAMES: usize = 12;

/// Clears `main_waiting` once the main thread receives the render app or unwinds.
struct WaitingGuard(Arc<RenderProgress>);

impl WaitingGuard {
    fn enter(progress: Arc<RenderProgress>) -> Self {
        progress.main_waiting.store(true, Ordering::Release);
        Self(progress)
    }
}

impl Drop for WaitingGuard {
    fn drop(&mut self) {
        self.0.main_waiting.store(false, Ordering::Release);
    }
}

/// Runs one render frame, sends the render app back to the main app, then runs the frame tail, so
/// the tail's work overlaps the next extraction. When the main thread is still busy (e.g. during a
/// simulation tick) and [`AutonomousFastRenderHook`] is installed, the render thread may present
/// bounded autonomous replay frames before returning the render app. Returns `false` when the main
/// app is gone.
///
/// `progress` times the update up to the send, which is when the main app gets the render app
/// back; the frame tail runs after that and is not part of the prediction.
fn update_and_return(
    mut render_app: SubApp,
    sender: &Sender<SubApp>,
    progress: &RenderProgress,
) -> bool {
    {
        #[cfg(feature = "trace")]
        let _sub_app_span = bevy_log::info_span!("sub app", name = ?RenderApp).entered();
        progress.begin();
        let handled_directly = render_app
            .world()
            .get_resource::<FastRenderFrame>()
            .is_some_and(|f| f.0)
            && render_app
                .world()
                .get_resource::<DirectFastRenderHook>()
                .copied()
                .is_some_and(|hook| (hook.0)(render_app.world_mut()));
        if handled_directly {
            if let Some(time_sender) = render_app.world().get_resource::<bevy_time::TimeSender>() {
                let _ = time_sender.0.try_send(Instant::now());
            }
        } else {
            render_app.update();
        }
    }
    let mut tail = render_app
        .world()
        .get_resource::<crate::renderer::RenderFrameTail>()
        .cloned();
    if !progress.main_waiting.load(Ordering::Acquire)
        && !sender.is_closed()
        && let Some(auto_hook) = render_app
            .world()
            .get_resource::<AutonomousFastRenderHook>()
            .copied()
    {
        for _ in 0..MAX_AUTONOMOUS_FRAMES {
            if let Some(frame_tail) = tail.take() {
                let _presenting = progress
                    .tail
                    .try_lock()
                    .expect("only one render app is in flight");
                frame_tail.run();
            }
            if progress.main_waiting.load(Ordering::Acquire) || sender.is_closed() {
                break;
            }
            progress.begin();
            if !(auto_hook.0)(render_app.world_mut()) {
                break;
            }
            tail = render_app
                .world()
                .get_resource::<crate::renderer::RenderFrameTail>()
                .cloned();
            if progress.main_waiting.load(Ordering::Acquire) || sender.is_closed() {
                break;
            }
        }
    }
    // Publish the barrier before the app. Unwinding a panicking tail releases it too.
    let _presenting = progress
        .tail
        .try_lock()
        .expect("only one render app is in flight");
    if !send_app(sender, render_app) {
        return false;
    }
    progress.end();
    if let Some(tail) = tail {
        tail.run();
    }
    true
}

/// True while the render world is executing a fast-replay frame that bypassed ExtractSchedule.
/// Automatically reset to `FastRenderFrame(false)` before every normal `renderer_extract`.
#[derive(bevy_ecs::resource::Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastRenderFrame(pub bool);

/// Render-world hook invoked directly by the pipelined render thread on `FastRenderFrame(true)`
/// frames before `render_app.update()`.
///
/// Returning `true` means the hook handled the frame directly (including scheduling any
/// deferred submission, presentation, and polling on `RenderFrameTail`), so `render_app.update()`
/// is skipped. Returning `false` falls back to `render_app.update()`.
#[derive(bevy_ecs::resource::Resource, Clone, Copy)]
pub struct DirectFastRenderHook(pub fn(&mut World) -> bool);

/// Render-world hook invoked by the pipelined render thread when the main thread is still busy
/// after a render frame finishes, allowing bounded autonomous replay frames without waiting for
/// the main thread's next handoff.
///
/// Returning `true` means one autonomous frame was scheduled on `RenderFrameTail`; returning
/// `false` stops autonomous replay immediately and returns the render app to the main thread.
#[derive(bevy_ecs::resource::Resource, Clone, Copy)]
pub struct AutonomousFastRenderHook(pub fn(&mut World) -> bool);

/// Receives the pipelined render app, marks `FastRenderFrame(true)`, runs `patch` directly
/// on the render world (completely skipping `ExtractSchedule`), and sends the render app
/// back to the render thread. Returns `false` if the render thread is gone or pipelined
/// rendering is inactive.
pub fn run_fast_render_frame(main_world: &mut World, patch: impl FnOnce(&mut World)) -> bool {
    // Drain any timestamp left by the previous full frame before blocking on the
    // currently in-flight render frame's `send_time`.
    if let Some(receiver) = main_world.get_resource::<bevy_time::TimeReceiver>() {
        while receiver.0.try_recv().is_ok() {}
    }
    handoff(main_world, |main_world, render_app| {
        // The just-completed render frame's `send_time` has now run before `render_app`
        // returned. Drain `TimeReceiver` again while the render thread is idle so the
        // upcoming fast frame's `send_time` always sees an empty bounded channel.
        if let Some(receiver) = main_world.get_resource::<bevy_time::TimeReceiver>() {
            while receiver.0.try_recv().is_ok() {}
        }
        let world = render_app.world_mut();
        world.insert_resource(FastRenderFrame(true));
        crate::view::screenshot::reset_replay_screenshots(world);
        world
            .run_system_cached(reset_replay_windows)
            .expect("window query has no required resources");
        patch(world);
    })
}

/// Retire presented views and consume extraction's one-frame configuration flags.
fn reset_replay_windows(mut windows: bevy_ecs::prelude::Query<&mut crate::view::ExtractedWindow>) {
    for mut window in &mut windows {
        if window.swap_chain_texture.is_none() {
            window.swap_chain_texture_view = None;
        }
        window.size_changed = false;
        window.present_mode_changed = false;
    }
}

fn renderer_extract(app_world: &mut World, _world: &mut World) {
    if !handoff(app_world, |world, render_app| {
        // If a fast-replay frame finished `send_time` after this full frame's `First`
        // `time_system`, drain that unconsumed timestamp before submitting the full frame.
        let was_fast = render_app
            .world()
            .get_resource::<FastRenderFrame>()
            .is_some_and(|frame| frame.0);
        if was_fast && let Some(receiver) = world.get_resource::<bevy_time::TimeReceiver>() {
            while receiver.0.try_recv().is_ok() {}
        }
        render_app
            .world_mut()
            .insert_resource(FastRenderFrame(false));
        render_app.extract(world);
    }) {
        app_world.write_message(AppExit::error());
    }
}

/// Pump main-thread work while waiting and return ownership after preparing the frame.
fn handoff(app_world: &mut World, prepare: impl FnOnce(&mut World, &mut SubApp)) -> bool {
    app_world
        .try_resource_scope(|world, mut render_channels: Mut<RenderAppChannels>| {
            // Only borrow the executor on a blocking receive. A ready app needs
            // neither a task scope nor a main-world executor removal and reinsertion.
            let render_app = render_channels.try_recv().or_else(|| {
                let _waiting = WaitingGuard::enter(render_channels.progress.clone());
                render_channels.try_recv_soon().or_else(|| {
                    ComputeTaskPool::get()
                        .scope_with_executor(
                            true,
                            Some(&world.resource::<MainThreadExecutor>().0),
                            |s| {
                                // Poll the receive on this thread: the scope ticks it while running
                                // main-thread tasks, and the render thread's send wakes this thread.
                                // Spawning it onto the pool would wake a worker every frame.
                                s.spawn_on_scope(async {
                                    render_channels.recv_for_extraction().await
                                });
                            },
                        )
                        .pop()
                        .unwrap()
                })
            });
            // The render thread is gone if it can neither send the render app back nor take it:
            // it panicked during the render update, or in its frame tail after returning the app.
            render_app.is_some_and(|mut render_app| {
                prepare(world, &mut render_app);
                render_channels.send_blocking(render_app)
            })
        })
        .unwrap_or(false)
}

#[cfg(all(test, feature = "multi_threaded"))]
mod tests {
    use super::*;
    use bevy_tasks::{block_on, TaskPool};
    use core::time::Duration;
    use std::{
        sync::mpsc,
        thread::{self, JoinHandle, ThreadId},
    };

    const TIMEOUT: Duration = Duration::from_secs(10);

    #[test]
    fn direct_hook_only_bypasses_update_for_handled_fast_frames() {
        use bevy_ecs::schedule::ScheduleLabel;

        #[derive(Resource)]
        struct Frame {
            handle: bool,
            invoked: bool,
            updated: bool,
        }

        for (fast, handle) in [(true, true), (true, false), (false, true)] {
            let mut app = SubApp::new();
            app.update_schedule = Some(crate::Render.intern());
            let (done, completed) = mpsc::channel();
            let tail = crate::renderer::RenderFrameTail::default();
            tail.defer(move || done.send(()).unwrap());
            let (time, ticks) = bevy_time::create_time_channels();
            app.insert_resource(time)
                .insert_resource(tail)
                .insert_resource(FastRenderFrame(fast))
                .insert_resource(Frame {
                    handle,
                    invoked: false,
                    updated: false,
                })
                .insert_resource(DirectFastRenderHook(|world| {
                    let mut frame = world.resource_mut::<Frame>();
                    frame.invoked = true;
                    frame.handle
                }))
                .add_systems(crate::Render, |world: &mut World| {
                    world.resource_mut::<Frame>().updated = true;
                });
            let (send, receive) = async_channel::bounded(1);
            assert!(update_and_return(app, &send, &RenderProgress::new()));
            let app = receive.try_recv().unwrap();
            let frame = app.world().resource::<Frame>();
            assert_eq!(frame.invoked, fast);
            assert_eq!(frame.updated, !(fast && handle));
            assert_eq!(ticks.0.try_recv().is_ok(), fast && handle);
            completed.try_recv().unwrap();
        }
    }

    #[test]
    fn autonomous_hook_runs_while_main_is_busy_and_yields_when_waiting() {
        use core::sync::atomic::AtomicUsize;

        #[derive(Resource)]
        struct Counter {
            runs: Arc<AtomicUsize>,
            tails: Arc<AtomicUsize>,
            stop_after: usize,
            waiting: Arc<RenderProgress>,
        }

        let runs = Arc::new(AtomicUsize::new(0));
        let tails = Arc::new(AtomicUsize::new(0));
        let progress = Arc::new(RenderProgress::new());
        let mut app = SubApp::new();
        let tail = crate::renderer::RenderFrameTail::default();
        let initial_tails = tails.clone();
        tail.defer(move || {
            initial_tails.fetch_add(1, Ordering::Relaxed);
        });
        app.insert_resource(tail)
            .insert_resource(FastRenderFrame(true))
            .insert_resource(Counter {
                runs: runs.clone(),
                tails: tails.clone(),
                stop_after: 3,
                waiting: progress.clone(),
            })
            .insert_resource(DirectFastRenderHook(|_| true))
            .insert_resource(AutonomousFastRenderHook(|world| {
                let count = world
                    .resource::<Counter>()
                    .runs
                    .fetch_add(1, Ordering::Relaxed)
                    + 1;
                let tails = world.resource::<Counter>().tails.clone();
                world
                    .resource::<crate::renderer::RenderFrameTail>()
                    .defer(move || {
                        tails.fetch_add(1, Ordering::Relaxed);
                    });
                if count >= world.resource::<Counter>().stop_after {
                    world
                        .resource::<Counter>()
                        .waiting
                        .main_waiting
                        .store(true, Ordering::Release);
                }
                true
            }));
        let (send, receive) = async_channel::bounded(1);
        assert!(update_and_return(app, &send, &progress));
        let _app = receive.try_recv().unwrap();
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(tails.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn handoff_reports_closed_receiver() {
        let (sender, receiver) = async_channel::bounded(1);
        assert!(send_app(&sender, SubApp::new()));
        let app = receiver.try_recv().unwrap();
        drop(receiver);
        assert!(!send_app(&sender, app));
    }

    // The executor must be created and ticked on the synthetic main thread.
    // Keep the test thread free to time out even if shutdown deadlocks.
    fn run_on_main_thread(test: impl FnOnce() + Send + 'static) {
        ComputeTaskPool::get_or_init(TaskPool::new);
        let (done_sender, done_receiver) = mpsc::channel();
        let main_thread = thread::spawn(move || {
            test();
            done_sender.send(()).unwrap();
        });

        done_receiver
            .recv_timeout(TIMEOUT)
            .expect("render shutdown did not finish");
        main_thread.join().unwrap();
    }

    fn start_render_thread(render_app: SubApp) -> (RenderAppChannels, JoinHandle<()>) {
        let main_thread_id = thread::current().id();
        let executor = MainThreadExecutor::new();
        let render_executor = executor.clone();
        let (app_to_render_sender, app_to_render_receiver) = async_channel::bounded::<SubApp>(1);
        let (render_to_app_sender, render_to_app_receiver) = async_channel::bounded::<SubApp>(1);
        let mut channels =
            RenderAppChannels::new(app_to_render_sender, render_to_app_receiver, executor);
        channels.send_blocking(render_app);

        let (queued_sender, queued_receiver) = mpsc::channel();
        let render_thread = thread::spawn(move || {
            let render_app = app_to_render_receiver.recv_blocking().unwrap();
            let task = render_executor.0.spawn(async move {
                assert_eq!(thread::current().id(), main_thread_id);
            });
            queued_sender.send(()).unwrap();
            block_on(task);
            render_to_app_sender.send_blocking(render_app).unwrap();
        });

        // Ensure shutdown encounters pending main-thread work, regardless of scheduling.
        queued_receiver.recv_timeout(TIMEOUT).unwrap();
        (channels, render_thread)
    }

    struct NotifyOnDrop(mpsc::Sender<ThreadId>);

    impl Drop for NotifyOnDrop {
        fn drop(&mut self) {
            self.0.send(thread::current().id()).unwrap();
        }
    }

    struct PanicOnDrop;

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("render app drop panic");
        }
    }

    #[test]
    fn spin_recv_takes_an_app_sent_while_it_polls() {
        let (sender, receiver) = async_channel::bounded::<SubApp>(1);
        let main = thread::spawn(move || {
            thread::sleep(Duration::from_millis(5));
            sender.send_blocking(SubApp::new()).unwrap();
            sender
        });
        assert!(spin_recv(&receiver, TIMEOUT).is_some());
        drop(main.join().unwrap());
    }

    #[test]
    fn spin_recv_gives_up_after_its_budget_or_on_a_closed_channel() {
        let (sender, receiver) = async_channel::bounded::<SubApp>(1);
        assert!(spin_recv(&receiver, Duration::from_micros(10)).is_none());
        assert!(spin_recv(&receiver, Duration::ZERO).is_none());
        drop(sender);
        assert!(spin_recv(&receiver, TIMEOUT).is_none());
    }

    #[test]
    fn render_thread_spins_only_with_hardware_threads_to_spare() {
        assert_eq!(render_app_spin(2), Duration::ZERO);
        assert!(render_app_spin(4) > Duration::ZERO);
    }

    /// Starts a single frame with the same handoff and completion barrier as the render loop.
    fn start_frame(
        tail_work: impl FnOnce() + Send + 'static,
    ) -> (RenderAppChannels, JoinHandle<bool>) {
        let (send, incoming) = async_channel::bounded(1);
        let (return_app, receive) = async_channel::bounded(1);
        let mut channels = RenderAppChannels::new(send, receive, MainThreadExecutor::new());
        let progress = channels.progress.clone();
        let tail = crate::renderer::RenderFrameTail::default();
        tail.defer(tail_work);
        let mut render_app = SubApp::new();
        render_app.insert_resource(tail);
        assert!(channels.send_blocking(render_app));
        let render_thread = thread::spawn(move || {
            update_and_return(incoming.recv_blocking().unwrap(), &return_app, &progress)
        });
        (channels, render_thread)
    }

    #[test]
    fn cancelling_recv_during_the_tail_preserves_the_render_app() {
        let (release, released) = mpsc::channel::<()>();
        let (started, presenting) = mpsc::channel();
        let (mut channels, render_thread) = start_frame(move || {
            started.send(()).unwrap();
            released.recv_timeout(TIMEOUT).unwrap();
        });
        presenting.recv_timeout(TIMEOUT).unwrap();
        assert!(block_on(bevy_tasks::poll_once(channels.recv())).is_none());
        release.send(()).unwrap();
        assert!(render_thread.join().unwrap());
        assert!(block_on(channels.recv()).is_some());
    }

    #[test]
    fn shutdown_receive_waits_for_the_last_present() {
        let (release, released) = mpsc::channel::<()>();
        let (started, presenting) = mpsc::channel();
        let (mut channels, render_thread) = start_frame(move || {
            started.send(()).unwrap();
            released.recv_timeout(TIMEOUT).unwrap();
        });
        presenting.recv_timeout(TIMEOUT).unwrap();
        let mut shutdown = core::pin::pin!(channels.recv());
        assert!(block_on(bevy_tasks::poll_once(&mut shutdown)).is_none());
        release.send(()).unwrap();
        let returned = block_on(shutdown).unwrap();
        assert!(render_thread.join().unwrap());
        drop(returned);
    }

    /// Extraction can overlap a blocked tail, but dropping the channels must drain it.
    #[test]
    fn drop_waits_for_the_tail_even_after_extraction_received_the_app() {
        run_on_main_thread(|| {
            let executor = MainThreadExecutor::new();
            let (finished, presented) = mpsc::channel();
            let (mut channels, render_thread) = start_frame(move || {
                // Only the main thread pumping its executor during shutdown can release the tail.
                block_on(executor.0.spawn(async {}));
                finished.send(()).unwrap();
            });
            let returned = block_on(channels.recv_for_extraction()).unwrap();
            assert!(presented.try_recv().is_err());
            drop(channels);
            presented
                .try_recv()
                .expect("present completed before drop returned");
            assert!(render_thread.join().unwrap());
            drop(returned);
        });
    }

    #[test]
    fn the_frame_tail_runs_after_the_render_app_is_sent_back() {
        let (release, released) = mpsc::channel::<()>();
        let (ran, tail_ran) = mpsc::channel::<()>();
        let (mut channels, render_thread) = start_frame(move || {
            released.recv_timeout(TIMEOUT).unwrap();
            ran.send(()).unwrap();
        });
        let returned = block_on(channels.recv_for_extraction()).unwrap();
        assert!(tail_ran.try_recv().is_err());
        release.send(()).unwrap();
        tail_ran.recv_timeout(TIMEOUT).unwrap();
        assert!(render_thread.join().unwrap());
        drop(returned);
    }

    #[test]
    fn try_recv_takes_only_a_render_app_that_was_sent_back() {
        run_on_main_thread(|| {
            let (app_to_render_sender, app_to_render_receiver) =
                async_channel::bounded::<SubApp>(1);
            let (render_to_app_sender, render_to_app_receiver) =
                async_channel::bounded::<SubApp>(1);
            let mut channels = RenderAppChannels::new(
                app_to_render_sender,
                render_to_app_receiver,
                MainThreadExecutor::new(),
            );
            channels.send_blocking(SubApp::new());
            assert!(channels.try_recv().is_none());

            let render_app = app_to_render_receiver.recv_blocking().unwrap();
            render_to_app_sender.send_blocking(render_app).unwrap();
            assert!(channels.try_recv().is_some());
            // The render app is back, so dropping the channels must not wait for it again.
            drop(channels);
        });
    }

    #[test]
    fn render_progress_predicts_only_after_a_full_update_and_while_one_runs() {
        // A clock started a second ago, so timestamps in the past stay above zero.
        let progress = RenderProgress {
            base: Instant::now() - Duration::from_secs(1),
            ..RenderProgress::new()
        };
        assert_eq!(progress.due_in(), None, "no update yet");
        progress.begin();
        assert_eq!(
            progress.due_in(),
            None,
            "no finished update to predict from"
        );
        progress.end();
        assert_eq!(progress.due_in(), None, "no update running");
        progress.begin();
        assert!(progress.due_in().is_some());
        progress.end();
        // The average follows the updates' lengths.
        progress.average.store(8_000, Ordering::Relaxed);
        progress
            .started
            .store(progress.now() - 16_000, Ordering::Relaxed);
        progress.end();
        assert!(progress.average.load(Ordering::Relaxed) >= 9_000);
    }

    #[test]
    fn the_main_thread_polls_only_with_hardware_threads_to_spare() {
        assert_eq!(main_spin_budget(2), Duration::ZERO);
        assert!(main_spin_budget(4) > Duration::ZERO);
    }

    fn channels_with_progress(
        started_ago: u64,
        average: u64,
        budget: Duration,
    ) -> (RenderAppChannels, Sender<SubApp>) {
        let (app_to_render_sender, _app_to_render_receiver) = async_channel::bounded::<SubApp>(1);
        let (render_to_app_sender, render_to_app_receiver) = async_channel::bounded::<SubApp>(1);
        let mut channels = RenderAppChannels::new(
            app_to_render_sender,
            render_to_app_receiver,
            MainThreadExecutor::new(),
        );
        channels.spin_budget = budget;
        let now = channels.progress.now();
        channels
            .progress
            .started
            .store(now.saturating_sub(started_ago).max(1), Ordering::Relaxed);
        channels.progress.average.store(average, Ordering::Relaxed);
        (channels, render_to_app_sender)
    }

    #[test]
    fn a_render_app_due_back_is_taken_when_it_arrives_during_the_poll() {
        // Due now, with a budget long enough that scheduling cannot make the test flaky.
        let (mut channels, sender) = channels_with_progress(1_000, 1_000, TIMEOUT);
        channels.render_app_in_render_thread = true;
        let render_thread = thread::spawn(move || {
            sender.send_blocking(SubApp::new()).unwrap();
            sender
        });
        assert!(channels.try_recv_soon().is_some());
        assert!(!channels.render_app_in_render_thread);
        drop(render_thread.join().unwrap());
    }

    #[test]
    fn a_render_app_not_due_soon_is_left_to_the_blocking_receive() {
        // Due in a second, well beyond the budget: no polling at all.
        let (mut channels, sender) =
            channels_with_progress(0, 1_000_000_000, Duration::from_micros(20));
        let start = Instant::now();
        assert!(channels.try_recv_soon().is_none());
        assert!(start.elapsed() < Duration::from_millis(500));
        // Without a budget it never polls either, even for an app that is already back.
        let (mut channels, sender2) = channels_with_progress(1_000, 1_000, Duration::ZERO);
        sender2.send_blocking(SubApp::new()).unwrap();
        assert!(channels.try_recv_soon().is_none());
        assert!(channels.try_recv().is_some());
        drop(sender);
    }

    #[test]
    fn renderer_extract_waits_for_the_render_app_while_running_main_thread_tasks() {
        #[derive(Resource)]
        struct Extracted;

        run_on_main_thread(|| {
            let main_thread_id = thread::current().id();
            let (app_to_render_sender, app_to_render_receiver) =
                async_channel::bounded::<SubApp>(1);
            let (render_to_app_sender, render_to_app_receiver) =
                async_channel::bounded::<SubApp>(1);
            let executor = MainThreadExecutor::new();
            let render_executor = executor.clone();
            let mut main_world = World::new();
            main_world.insert_resource(executor.clone());
            let mut channels =
                RenderAppChannels::new(app_to_render_sender, render_to_app_receiver, executor);
            let mut render_app = SubApp::new();
            render_app.set_extract(|_, render_world| render_world.insert_resource(Extracted));
            channels.send_blocking(render_app);
            main_world.insert_resource(channels);

            // The render thread keeps the app until a main-thread task has run, then takes the
            // extracted app back.
            let render_thread = thread::spawn(move || {
                let render_app = app_to_render_receiver.recv_blocking().unwrap();
                block_on(render_executor.0.spawn(async move {
                    assert_eq!(thread::current().id(), main_thread_id);
                }));
                render_to_app_sender.send_blocking(render_app).unwrap();
                let render_app = app_to_render_receiver.recv_blocking().unwrap();
                (
                    render_app.world().contains_resource::<Extracted>(),
                    render_to_app_sender,
                    render_app,
                )
            });

            renderer_extract(&mut main_world, &mut World::new());

            let (extracted, render_to_app_sender, render_app) = render_thread.join().unwrap();
            assert!(extracted);
            // Return the app so the channels' drop does not wait for it.
            render_to_app_sender.send_blocking(render_app).unwrap();
        });
    }

    #[test]
    fn fast_render_patches_without_extract_and_normal_handoff_resets_the_marker() {
        #[derive(Resource)]
        struct Extracted;

        run_on_main_thread(|| {
            let (app_to_render_sender, app_to_render_receiver) =
                async_channel::bounded::<SubApp>(1);
            let (render_to_app_sender, render_to_app_receiver) =
                async_channel::bounded::<SubApp>(1);
            let executor = MainThreadExecutor::new();
            let mut main_world = World::new();
            main_world.insert_resource(executor.clone());
            main_world.insert_resource(RenderAppChannels::new(
                app_to_render_sender,
                render_to_app_receiver,
                executor,
            ));
            let mut render_app = SubApp::new();
            #[derive(Resource)]
            struct Patched;
            let window = main_world.spawn_empty().id();
            let mut targets = crate::view::screenshot::RenderScreenshotTargets::default();
            targets.insert(
                main_world.spawn_empty().id(),
                bevy_camera::RenderTarget::Window(bevy_window::WindowRef::Entity(window))
                    .normalize(None)
                    .unwrap(),
            );
            assert!(targets.captures_window(window));
            render_app.world_mut().insert_resource(targets);
            render_app.set_extract(|_, render_world| {
                assert!(!render_world.resource::<FastRenderFrame>().0);
                render_world.insert_resource(Extracted);
            });
            render_to_app_sender.send_blocking(render_app).unwrap();
            assert!(!run_fast_render_frame(&mut World::new(), |_| panic!()));
            assert!(run_fast_render_frame(&mut main_world, |world| {
                assert!(world.resource::<FastRenderFrame>().0);
                let targets = world.resource::<crate::view::screenshot::RenderScreenshotTargets>();
                assert!(targets.is_empty());
                assert!(!targets.captures_window(window));
                world.insert_resource(Patched);
            }));
            let render_app = app_to_render_receiver.try_recv().unwrap();
            assert!(!render_app.world().contains_resource::<Extracted>());
            assert!(render_app.world().contains_resource::<Patched>());
            render_to_app_sender.send_blocking(render_app).unwrap();

            renderer_extract(&mut main_world, &mut World::new());

            let render_app = app_to_render_receiver.try_recv().unwrap();
            assert!(render_app.world().contains_resource::<Extracted>());
            // Return the app so the channels' drop does not wait for it.
            render_to_app_sender.send_blocking(render_app).unwrap();
        });
    }

    #[test]
    fn drop_pumps_main_thread_executor_to_avoid_shutdown_deadlock() {
        run_on_main_thread(|| {
            let main_thread_id = thread::current().id();
            let (dropped_sender, dropped_receiver) = mpsc::channel();
            let mut render_app = SubApp::new();
            render_app
                .world_mut()
                .insert_non_send(NotifyOnDrop(dropped_sender));
            let (channels, render_thread) = start_render_thread(render_app);

            drop(channels);

            render_thread.join().unwrap();
            assert_eq!(
                dropped_receiver.recv_timeout(TIMEOUT).unwrap(),
                main_thread_id
            );
        });
    }

    #[test]
    fn drop_suppresses_render_app_drop_panic_during_unwind() {
        run_on_main_thread(|| {
            let mut render_app = SubApp::new();
            render_app.world_mut().insert_non_send(PanicOnDrop);
            let (channels, render_thread) = start_render_thread(render_app);

            let result = catch_unwind(AssertUnwindSafe(move || {
                let _channels = channels;
                panic!("main app panic");
            }));

            assert_eq!(
                result.unwrap_err().downcast_ref::<&str>(),
                Some(&"main app panic")
            );
            render_thread.join().unwrap();
        });
    }

    #[test]
    fn drop_propagates_render_app_drop_panic_without_existing_panic() {
        run_on_main_thread(|| {
            let mut render_app = SubApp::new();
            render_app.world_mut().insert_non_send(PanicOnDrop);
            let (channels, render_thread) = start_render_thread(render_app);

            let result = catch_unwind(AssertUnwindSafe(|| drop(channels)));

            assert_eq!(
                result.unwrap_err().downcast_ref::<&str>(),
                Some(&"render app drop panic")
            );
            render_thread.join().unwrap();
        });
    }

    /// A render thread that returned the render app and then panicked in its frame tail is gone
    /// by the time the main app sends the extracted app back. That send must end the app with an
    /// error, as a panic during the render update does, instead of panicking the main thread.
    #[test]
    fn a_render_thread_gone_after_returning_the_app_ends_the_app_with_an_error() {
        run_on_main_thread(|| {
            let (app_to_render_sender, app_to_render_receiver) =
                async_channel::bounded::<SubApp>(1);
            let (render_to_app_sender, render_to_app_receiver) =
                async_channel::bounded::<SubApp>(1);
            let executor = MainThreadExecutor::new();
            let mut main_world = World::new();
            main_world.init_resource::<bevy_ecs::message::Messages<AppExit>>();
            main_world.insert_resource(executor.clone());
            let mut channels =
                RenderAppChannels::new(app_to_render_sender, render_to_app_receiver, executor);
            channels.send_blocking(SubApp::new());
            main_world.insert_resource(channels);
            // The render thread sends the app back, then dies before taking the next one.
            let render_app = app_to_render_receiver.recv_blocking().unwrap();
            render_to_app_sender.send_blocking(render_app).unwrap();
            drop(app_to_render_receiver);

            renderer_extract(&mut main_world, &mut World::new());

            let exits = main_world.resource::<bevy_ecs::message::Messages<AppExit>>();
            assert_eq!(
                exits.iter_current_update_messages().collect::<Vec<_>>(),
                [&AppExit::error()]
            );
            assert!(
                !main_world
                    .resource::<RenderAppChannels>()
                    .render_app_in_render_thread,
                "the unsent render app was dropped here, so shutdown must not wait for it"
            );
        });
    }
}
