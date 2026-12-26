use crate::renderer::wgpu_wrapper;
use crate::sync_world::{MainEntity, RenderEntity, SyncToRenderWorld};
use crate::{camera::extract_cameras, renderer::RenderQueue};
use crate::{
    render_resource::{SurfaceTexture, TextureView},
    renderer::{RenderAdapter, RenderDevice, RenderInstance},
    Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
};
use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::ScheduleConfigs;
use bevy_ecs::system::{RunSystemOnce, ScheduleSystem};
use bevy_log::{debug, info, warn};
use bevy_math::UVec2;
use bevy_utils::default;
use bevy_window::{
    CompositeAlphaMode, PresentMode, PrimaryWindow, RawHandleWrapper, Window, WindowClosing,
};
use core::num::NonZero;
use wgpu::{
    SurfaceConfiguration, SurfaceTargetUnsafe, TextureFormat, TextureUsages, TextureViewDescriptor,
};

mod lifecycle;
pub mod screenshot;

pub use lifecycle::window_size_is_valid;
use lifecycle::{present_frame, replace_surface, SurfaceRecovery};

use screenshot::{RenderScreenshotTargets, ScreenshotPlugin};

use super::{attach_deferred_outputs, DeferredOutput};

pub struct WindowRenderPlugin;

impl Plugin for WindowRenderPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ScreenshotPlugin);

        // We need to sync the window entity in the render world
        // We can't use [`SyncComponentPlugin`] because it would introduce `bevy_render` as
        // a dependency to `bevy_window`
        {
            app.add_observer(|trigger: On<Add<Window>>, mut commands: Commands| {
                commands
                    .entity(trigger.entity)
                    .insert(SyncToRenderWorld::default());
            });

            // The primary window gets added before this plugin so we can't rely on the observer
            let _ = app.world_mut().run_system_once(
                |mut commands: Commands, windows: Query<Entity, With<Window>>| {
                    for entity in &windows {
                        commands.entity(entity).insert(SyncToRenderWorld::default());
                    }
                },
            );
        }

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_systems(ExtractSchedule, extract_windows.before(extract_cameras))
                .add_systems(
                    Render,
                    create_surfaces
                        .run_if(need_surface_configuration)
                        .before(prepare_windows),
                )
                .add_systems(Render, prepare_windows.in_set(RenderSystems::PrepareViews))
                .add_systems(Render, deferred_acquisition_systems());
        }
    }
}

fn deferred_acquisition_systems() -> ScheduleConfigs<ScheduleSystem> {
    (acquire_deferred_swap_chains, attach_deferred_outputs)
        .chain()
        .after(RenderSystems::Prepare)
        .before(RenderSystems::Render)
}

/// Opts the render world into acquiring swap chain textures after [`RenderSystems::Prepare`]
/// instead of in [`RenderSystems::PrepareViews`], so preparing and queueing the frame overlap the
/// wait for a free texture.
///
/// Until [`acquire_deferred_swap_chains`] runs, a [`ViewTarget`](super::ViewTarget) that outputs
/// to a window has no [`out_texture`](super::ViewTarget::out_texture). Its
/// [`out_texture_size`](super::ViewTarget::out_texture_size) and
/// [`out_texture_view_format`](super::ViewTarget::out_texture_view_format) are known, so an app
/// that enables this must read those while preparing. If no texture can be acquired, the
/// [`ViewTarget`](super::ViewTarget) is removed before [`RenderSystems::Render`]. As with early
/// acquisition, a camera with [`ClearColorConfig::None`](bevy_camera::ClearColorConfig::None)
/// keeps its [`ViewTarget`](super::ViewTarget), without an output.
///
/// A window with a pending screenshot still acquires in [`RenderSystems::PrepareViews`], because
/// a capture is only prepared once its frame can be shown. Bevy never inserts this resource.
#[derive(Resource, Default)]
pub struct DeferSwapChainAcquisition;

#[derive(Component)]
pub struct ExtractedWindow {
    pub physical_width: u32,
    pub physical_height: u32,
    pub present_mode: PresentMode,
    pub desired_maximum_frame_latency: Option<NonZero<u32>>,
    /// Note: this will not always be the swap chain texture view. When taking a screenshot,
    /// this will point to an alternative texture instead to allow for copying the render result
    /// to CPU memory.
    pub swap_chain_texture_view: Option<TextureView>,
    pub swap_chain_texture: Option<SurfaceTexture>,
    pub swap_chain_texture_format: Option<TextureFormat>,
    /// This is an srgb view of [`ExtractedWindow::swap_chain_texture_format`]
    /// so that in shaders we are always in linear space.
    pub swap_chain_texture_view_format: Option<TextureFormat>,
    pub size_changed: bool,
    pub present_mode_changed: bool,
    pub alpha_mode: CompositeAlphaMode,
    /// Whether this window needs an initial buffer commit.
    ///
    /// On Wayland, windows must present at least once before they are shown.
    /// See <https://wayland.app/protocols/xdg-shell#xdg_surface>
    pub needs_initial_present: bool,
}

impl ExtractedWindow {
    /// Whether this window fits the device's render-target limits.
    pub fn is_drawable(&self, max_texture_dimension_2d: u32) -> bool {
        window_size_is_valid(
            self.physical_width,
            self.physical_height,
            max_texture_dimension_2d,
        )
    }

    /// The queue depth to request for this window's surface, before wgpu clamps it.
    fn requested_frame_latency(&self) -> u32 {
        self.desired_maximum_frame_latency
            .map_or(DEFAULT_DESIRED_MAXIMUM_FRAME_LATENCY, NonZero::get)
    }

    /// Releases both retained handles before configuring or replacing a surface.
    fn clear_swapchain_texture(&mut self) {
        self.swap_chain_texture_view = None;
        self.swap_chain_texture = None;
    }

    fn set_swapchain_texture(&mut self, frame: wgpu::SurfaceTexture) {
        self.swap_chain_texture_view_format = Some(frame.texture.format().add_srgb_suffix());
        let texture_view_descriptor = TextureViewDescriptor {
            format: self.swap_chain_texture_view_format,
            ..default()
        };
        self.swap_chain_texture_view = Some(TextureView::from(
            frame.texture.create_view(&texture_view_descriptor),
        ));
        self.swap_chain_texture = Some(SurfaceTexture::from(frame));
    }

    fn has_swapchain_texture(&self) -> bool {
        self.swap_chain_texture_view.is_some() && self.swap_chain_texture.is_some()
    }

    pub fn present(&mut self, queue: &RenderQueue) {
        self.present_with(|surface_texture| surface_texture.present(queue));
    }

    /// Takes this frame's swap chain texture, if any, and hands it to `present`.
    pub fn present_with(&mut self, present: impl FnOnce(SurfaceTexture)) {
        present_frame(
            self.swap_chain_texture.take(),
            &mut self.needs_initial_present,
            present,
        );
    }
}

fn extract_windows(
    mut commands: Commands,
    mut extracted_windows: Query<&mut ExtractedWindow>,
    mut closing: Extract<MessageReader<WindowClosing>>,
    windows: Extract<Query<(RenderEntity, &Window, &RawHandleWrapper, Has<PrimaryWindow>)>>,
    mut removed: Extract<RemovedComponents<RawHandleWrapper>>,
    mut removed_primary: Extract<RemovedComponents<PrimaryWindow>>,
    mapper: Extract<Query<&RenderEntity>>,
) {
    for (render_entity, window, handle, is_primary) in windows.iter() {
        if is_primary {
            commands.entity(render_entity).insert(PrimaryWindow);
        }

        let (new_width, new_height) = (
            window.resolution.physical_width(),
            window.resolution.physical_height(),
        );

        let Ok(mut extracted_window) = extracted_windows.get_mut(render_entity) else {
            commands.entity(render_entity).insert((
                ExtractedWindow {
                    physical_width: new_width,
                    physical_height: new_height,
                    present_mode: window.present_mode,
                    desired_maximum_frame_latency: window.desired_maximum_frame_latency,
                    swap_chain_texture: None,
                    swap_chain_texture_view: None,
                    size_changed: false,
                    swap_chain_texture_format: None,
                    swap_chain_texture_view_format: None,
                    present_mode_changed: false,
                    alpha_mode: window.composite_alpha_mode,
                    needs_initial_present: true,
                },
                handle.clone(),
            ));
            continue;
        };

        if extracted_window.swap_chain_texture.is_none() {
            // If we called present on the previous swap-chain texture last update,
            // then drop the swap chain frame here, otherwise we can keep it for the
            // next update as an optimization. `prepare_windows` will only acquire a new
            // swap chain texture if needed.
            extracted_window.swap_chain_texture_view = None;
        }

        extracted_window.size_changed = new_width != extracted_window.physical_width
            || new_height != extracted_window.physical_height;
        extracted_window.present_mode_changed =
            window.present_mode != extracted_window.present_mode;

        if extracted_window.size_changed {
            debug!(
                "Window size changed from {}x{} to {}x{}",
                extracted_window.physical_width,
                extracted_window.physical_height,
                new_width,
                new_height
            );
            extracted_window.physical_width = new_width;
            extracted_window.physical_height = new_height;
        }

        if extracted_window.present_mode_changed {
            debug!(
                "Window Present Mode changed from {:?} to {:?}",
                extracted_window.present_mode, window.present_mode
            );
            extracted_window.present_mode = window.present_mode;
        }

        extracted_window.desired_maximum_frame_latency = window.desired_maximum_frame_latency;
    }

    // Remove the components instead of despawn the synced render entity here:
    // `RawHandleWrapper` removal is not necessarily
    // terminal. On Android the native window is destroyed (and its handle removed) when the app
    // suspends, but the window entity survives and is given a new handle on resume. Despawning
    // would leave the `SubEntity` on the main world entity pointing at a dead entity, and the
    // next round of extraction would panic when reusing it.
    //
    // The render entity is only ever despawned by the entity sync system once the main world
    // window entity is actually destroyed. Here we only tear down the surface and drop the
    // extracted window data; extraction and `create_surfaces` will recreate them whenever the
    // window has a (new) `RawHandleWrapper` again.
    for closing_window in closing.read() {
        if let Ok(render_entity) = mapper.get(closing_window.window) {
            commands
                .entity(render_entity.entity())
                .remove::<(ExtractedWindow, RawHandleWrapper, SurfaceData)>();
        }
    }
    for removed_window in removed.read() {
        if let Ok(render_entity) = mapper.get(removed_window) {
            commands
                .entity(render_entity.entity())
                .remove::<(ExtractedWindow, RawHandleWrapper, SurfaceData)>();
        }
    }
    for removed_window in removed_primary.read() {
        if let Ok(render_entity) = mapper.get(removed_window) {
            commands
                .entity(render_entity.entity())
                .remove::<PrimaryWindow>();
        }
    }
}

// TODO: what lifetime should this be?
wgpu_wrapper!(struct WgpuSurface(wgpu::Surface<'static>));

#[derive(Component)]
pub struct SurfaceData {
    surface: Option<WgpuSurface>,
    recovery: SurfaceRecovery,
    configuration: SurfaceConfiguration,
    texture_view_format: Option<TextureFormat>,
    /// Whether [`acquire_deferred_swap_chains`] acquires this frame's texture.
    acquire_deferred: bool,
    /// Replaces acquisition, which the noop backend cannot do.
    #[cfg(test)]
    acquisition_stub: Option<tests::AcquisitionStub>,
}

impl SurfaceData {
    /// The output views get once this frame's deferred texture is acquired.
    pub(super) fn deferred_output(&self) -> Option<DeferredOutput> {
        self.acquire_deferred.then(|| DeferredOutput {
            size: UVec2::new(self.configuration.width, self.configuration.height),
            view_format: self.configuration.format.add_srgb_suffix(),
        })
    }

    /// The window's surface, for capability and display queries.
    /// Returns no surface while a failed recreation is waiting to be retried.
    pub fn surface(&self) -> Option<&wgpu::Surface<'static>> {
        self.surface.as_deref()
    }

    fn current_texture(&self) -> wgpu::CurrentSurfaceTexture {
        #[cfg(test)]
        if let Some(stub) = &self.acquisition_stub {
            return stub.acquire();
        }
        self.surface().unwrap().get_current_texture()
    }

    /// Whether retained views must be released before the next configuration.
    pub fn needs_reconfiguration(&self) -> bool {
        self.recovery.needs_configuration()
    }

    /// The configuration currently applied to the surface.
    pub fn configuration(&self) -> &SurfaceConfiguration {
        &self.configuration
    }

    /// Reconfigures the surface with `format` and `color_space`. Later resizes and present-mode
    /// changes keep both. Drop the window's swap chain texture before calling this.
    pub fn set_format(
        &mut self,
        render_device: &RenderDevice,
        format: TextureFormat,
        color_space: wgpu::SurfaceColorSpace,
    ) {
        self.texture_view_format = srgb_view_format(format);
        self.configuration.format = format;
        self.configuration.color_space = color_space;
        self.configuration.view_formats = self.texture_view_format.into_iter().collect();
        if let Some(surface) = self.surface() {
            render_device.configure_surface(surface, &self.configuration);
        }
    }

    /// Whether `window` requests a queue depth other than the configured one. Compares requests,
    /// so a depth wgpu clamps is not configured again every frame.
    pub(super) fn frame_latency_changed(&self, window: &ExtractedWindow) -> bool {
        self.configuration.desired_maximum_frame_latency != window.requested_frame_latency()
    }

    /// Reconfigures the surface with a new queue depth and otherwise unchanged settings. Drop
    /// every view of the window's swap chain texture before calling this.
    fn set_frame_latency(&mut self, render_device: &RenderDevice, frame_latency: u32) {
        self.configuration.desired_maximum_frame_latency = frame_latency;
        if let Some(surface) = self.surface() {
            render_device.configure_surface(surface, &self.configuration);
        }
    }
}

/// The sRGB view format shaders render through, when it differs from a non-sRGB `format`.
fn srgb_view_format(format: TextureFormat) -> Option<TextureFormat> {
    (!format.is_srgb()).then(|| format.add_srgb_suffix())
}

/// Obtains a swapchain texture for rendering, or leaves that to [`acquire_deferred_swap_chains`]
/// when [`DeferSwapChainAcquisition`] is present.
///
/// NOTE: `get_current_texture` in `prepare_windows` can take a long time if the GPU workload is
/// the performance bottleneck. This can be seen in profiles as multiple prepare-set systems all
/// taking an unusually long time to complete, and all finishing at about the same time as the
/// `prepare_windows` system. Improvements in bevy are planned to avoid this happening when it
/// should not but it will still happen as it is easy for a user to create a large GPU workload
/// relative to the GPU performance and/or CPU workload.
/// This can be caused by many reasons, but several of them are:
/// - GPU workload is more than your current GPU can manage
/// - Error / performance bug in your custom shaders
/// - wgpu was unable to detect a proper GPU hardware-accelerated device given the chosen
///   [`Backends`](crate::settings::Backends), [`WgpuLimits`](crate::settings::WgpuLimits),
///   and/or [`WgpuFeatures`](crate::settings::WgpuFeatures). For example, on Windows currently
///   `DirectX 11` is not supported by wgpu 0.12 and so if your GPU/drivers do not support Vulkan,
///   it may be that a software renderer called "Microsoft Basic Render Driver" using `DirectX 12`
///   will be chosen and performance will be very poor. This is visible in a log message that is
///   output during renderer initialization.
///   Another alternative is to try to use [`ANGLE`](https://github.com/gfx-rs/wgpu#angle) and
///   [`Backends::GL`](crate::settings::Backends::GL) with the `gles` feature enabled if your
///   GPU/drivers support `OpenGL 4.3` / `OpenGL ES 3.0` or later.
pub fn prepare_windows(
    mut windows: Query<(MainEntity, &mut ExtractedWindow, Option<&mut SurfaceData>)>,
    render_device: Res<RenderDevice>,
    sorted_cameras: Res<crate::camera::SortedCameras>,
    defer: Option<Res<DeferSwapChainAcquisition>>,
    screenshots: Option<Res<RenderScreenshotTargets>>,
    #[cfg(target_os = "linux")] render_instance: Res<RenderInstance>,
) {
    for (main_entity, mut window, mut maybe_surface_data) in &mut windows {
        // A window disabled before its late acquisition still has last frame's decision.
        if let Some(surface_data) = &mut maybe_surface_data {
            surface_data.acquire_deferred = false;
        }
        if !window.is_drawable(render_device.limits().max_texture_dimension_2d) {
            window.clear_swapchain_texture();
            continue;
        }
        // Skip acquiring a swap-chain texture for windows that no camera
        // targets. This avoids a wasted clear pass in
        // `handle_uncovered_swap_chains` that triggers a DMA-fence fd leak on
        // Adreno 740 (Quest 3). The exception is windows that still need their
        // initial present (required on Wayland).
        let is_camera_target = sorted_cameras.0.iter().any(|c| {
            matches!(
                &c.target,
                Some(bevy_camera::NormalizedRenderTarget::Window(w)) if w.entity() == main_entity
            ) && matches!(c.output_mode, bevy_camera::CameraOutputMode::Write { .. })
        });
        if !is_camera_target && !window.needs_initial_present {
            continue;
        }

        let Some(mut surface_data) = maybe_surface_data else {
            continue;
        };
        if surface_data.needs_reconfiguration() || surface_data.surface.is_none() {
            continue;
        }

        // We didn't present the previous frame, so we can keep using our existing swapchain texture.
        if window.has_swapchain_texture() && !window.size_changed && !window.present_mode_changed {
            continue;
        }

        if defer.is_some()
            && !screenshots
                .as_ref()
                .is_some_and(|s| s.captures_window(main_entity))
        {
            // Extraction skips a disabled main window, which leaves the view of a presented texture.
            window.swap_chain_texture_view = None;
            let format = surface_data.configuration.format;
            window.swap_chain_texture_format = Some(format);
            window.swap_chain_texture_view_format = Some(format.add_srgb_suffix());
            surface_data.acquire_deferred = true;
            continue;
        }

        acquire_swap_chain_texture(
            &mut window,
            &mut surface_data,
            &render_device,
            #[cfg(target_os = "linux")]
            &render_instance,
        );
    }
}

/// Acquires the swap chain textures [`prepare_windows`] deferred, at most one per window.
///
/// Runs between [`RenderSystems::Prepare`] and [`RenderSystems::Render`], and does nothing unless
/// [`DeferSwapChainAcquisition`] is present.
pub fn acquire_deferred_swap_chains(
    mut windows: Query<(&mut ExtractedWindow, &mut SurfaceData)>,
    render_device: Res<RenderDevice>,
    #[cfg(target_os = "linux")] render_instance: Res<RenderInstance>,
) {
    for (mut window, mut surface_data) in &mut windows {
        if !surface_data.acquire_deferred {
            continue;
        }
        surface_data.acquire_deferred = false;
        acquire_swap_chain_texture(
            &mut window,
            &mut surface_data,
            &render_device,
            #[cfg(target_os = "linux")]
            &render_instance,
        );
    }
}

/// Acquires the window's next swap chain texture, or schedules a repair of its surface.
fn acquire_swap_chain_texture(
    window: &mut ExtractedWindow,
    surface_data: &mut SurfaceData,
    render_device: &RenderDevice,
    #[cfg(target_os = "linux")] render_instance: &RenderInstance,
) {
    // A recurring issue is hitting `wgpu::SurfaceError::Timeout` on certain Linux
    // mesa driver implementations. This seems to be a quirk of some drivers.
    // We'd rather keep panicking when not on Linux mesa, because in those case,
    // the `Timeout` is still probably the symptom of a degraded unrecoverable
    // application state.
    // see https://github.com/bevyengine/bevy/pull/5957
    // and https://github.com/gfx-rs/wgpu/issues/1218
    #[cfg(target_os = "linux")]
    let may_erroneously_timeout = || {
        bevy_tasks::IoTaskPool::get().scope(|scope| {
            scope.spawn(async {
                render_instance
                    .enumerate_adapters(wgpu::Backends::VULKAN)
                    .await
                    .iter()
                    .any(|adapter| {
                        let name = adapter.get_info().name;
                        name.starts_with("Radeon")
                            || name.starts_with("AMD")
                            || name.starts_with("Intel")
                    })
            });
        })[0]
    };

    // Acquisition already reports Validation in its result. Capture that error here so
    // the uncaptured-error handler does not stop rendering before repair can run.
    // Dropping the guard pops it without waiting on a GPU or browser promise.
    let validation = render_device
        .wgpu_device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let result = surface_data.current_texture();
    drop(validation);
    surface_data.recovery.observe(&result);
    match result {
        wgpu::CurrentSurfaceTexture::Success(surface_texture)
        | wgpu::CurrentSurfaceTexture::Suboptimal(surface_texture) => {
            window.set_swapchain_texture(surface_texture);
        }
        #[cfg(target_os = "linux")]
        wgpu::CurrentSurfaceTexture::Timeout if may_erroneously_timeout() => {
            bevy_log::trace!(
                "Couldn't get swap chain texture. This is probably a quirk \
                    of your Linux GPU driver, so it can be safely ignored."
            );
        }
        wgpu::CurrentSurfaceTexture::Outdated => window.clear_swapchain_texture(),
        result @ (wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Validation) => {
            // Recovery runs next frame, after attachments and camera outputs are released.
            warn!("Surface acquisition failed; scheduling repair: {result:?}");
            window.clear_swapchain_texture();
        }
        wgpu::CurrentSurfaceTexture::Occluded => {}
        other => {
            bevy_log::error!("Couldn't get swap chain texture: {other:?}");
        }
    }
    window.swap_chain_texture_format = Some(surface_data.configuration.format);
}

pub fn need_surface_configuration(
    windows: Query<(&ExtractedWindow, Option<&SurfaceData>)>,
    render_device: Res<RenderDevice>,
) -> bool {
    for (window, surface) in &windows {
        if window.is_drawable(render_device.limits().max_texture_dimension_2d)
            && (surface.is_none_or(|surface| {
                surface.needs_reconfiguration() || surface.frame_latency_changed(window)
            }) || window.size_changed
                || window.present_mode_changed)
        {
            return true;
        }
    }
    false
}

// 2 is wgpu's default/what we've been using so far.
// 1 is the minimum, but may cause lower framerates due to the cpu waiting for the gpu to finish
// all work for the previous frame before starting work on the next frame, which then means the gpu
// has to wait for the cpu to finish to start on the next frame.
const DEFAULT_DESIRED_MAXIMUM_FRAME_LATENCY: u32 = 2;

/// Creates window surfaces.
pub fn create_surfaces(
    mut commands: Commands,
    // By accessing a NonSend resource, we tell the scheduler to put this system on the main thread,
    // which is necessary for some OS's
    #[cfg(any(target_os = "macos", target_os = "ios"))] _marker: bevy_ecs::system::NonSendMarker,
    mut windows: Query<(
        Entity,
        &mut ExtractedWindow,
        &RawHandleWrapper,
        Option<&mut SurfaceData>,
    )>,
    render_instance: Res<RenderInstance>,
    render_adapter: Res<RenderAdapter>,
    render_device: Res<RenderDevice>,
) {
    for (entity, mut window, handle, mut maybe_surface_data) in &mut windows {
        if !window.is_drawable(render_device.limits().max_texture_dimension_2d) {
            window.clear_swapchain_texture();
            continue;
        }
        let Some(data) = maybe_surface_data.as_mut() else {
            let surface_target = SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(handle.get_display_handle()),
                raw_window_handle: handle.get_window_handle(),
            };
            // SAFETY: The window handles in ExtractedWindows will always be valid objects to create surfaces on
            let surface = unsafe {
                // NOTE: On some OSes this MUST be called from the main thread.
                // As of wgpu 0.15, only fallible if the given window is a HTML canvas and obtaining a WebGPU or WebGL2 context fails.
                render_instance
                    .create_surface_unsafe(surface_target)
                    .expect("Failed to create wgpu surface")
            };
            let caps = surface.get_capabilities(&render_adapter);
            let present_mode = present_mode(&window, &caps);
            let formats = caps.formats;
            // For future HDR output support, we'll need to request a format that supports HDR,
            // but as of wgpu 0.15 that is not yet supported.
            // Prefer sRGB formats for surfaces, but fall back to first available format if no sRGB formats are available.
            let mut format = *formats.first().expect("No supported formats for surface");
            for available_format in formats {
                // Rgba8UnormSrgb and Bgra8UnormSrgb and the only sRGB formats wgpu exposes that we can use for surfaces.
                if available_format == TextureFormat::Rgba8UnormSrgb
                    || available_format == TextureFormat::Bgra8UnormSrgb
                {
                    format = available_format;
                    break;
                }
            }

            let texture_view_format = srgb_view_format(format);
            let configuration = SurfaceConfiguration {
                format,
                width: window.physical_width,
                height: window.physical_height,
                usage: TextureUsages::RENDER_ATTACHMENT,
                present_mode,
                desired_maximum_frame_latency: window.requested_frame_latency(),
                alpha_mode: match window.alpha_mode {
                    CompositeAlphaMode::Auto => wgpu::CompositeAlphaMode::Auto,
                    CompositeAlphaMode::Opaque => wgpu::CompositeAlphaMode::Opaque,
                    CompositeAlphaMode::PreMultiplied => wgpu::CompositeAlphaMode::PreMultiplied,
                    CompositeAlphaMode::PostMultiplied => wgpu::CompositeAlphaMode::PostMultiplied,
                    CompositeAlphaMode::Inherit => wgpu::CompositeAlphaMode::Inherit,
                },
                view_formats: match texture_view_format {
                    Some(format) => vec![format],
                    None => vec![],
                },
                color_space: wgpu::SurfaceColorSpace::Auto,
            };

            render_device.configure_surface(&surface, &configuration);

            commands.entity(entity).insert(SurfaceData {
                surface: Some(WgpuSurface::new(surface)),
                recovery: SurfaceRecovery::default(),
                configuration,
                texture_view_format,
                acquire_deferred: false,
                #[cfg(test)]
                acquisition_stub: None,
            });
            continue;
        };

        if window.size_changed || window.present_mode_changed || data.needs_reconfiguration() {
            window.clear_swapchain_texture();
            if data.recovery.needs_recreation() {
                let result = replace_surface(&mut data.surface, || {
                    // SAFETY: The extracted handle remains valid, and this system runs on the
                    // main thread on platforms that require surface creation there.
                    unsafe {
                        render_instance.create_surface_unsafe(SurfaceTargetUnsafe::RawHandle {
                            raw_display_handle: Some(handle.get_display_handle()),
                            raw_window_handle: handle.get_window_handle(),
                        })
                    }
                    .map(WgpuSurface::new)
                });
                if let Err(error) = result {
                    warn!("Couldn't recreate window surface: {error}");
                    continue;
                }
            }
            data.configuration.width = window.physical_width;
            data.configuration.height = window.physical_height;
            data.configuration.desired_maximum_frame_latency = window.requested_frame_latency();
            let caps = data.surface().unwrap().get_capabilities(&render_adapter);
            data.configuration.present_mode = present_mode(&window, &caps);
            render_device.configure_surface(data.surface().unwrap(), &data.configuration);
            data.recovery.configured();
        } else if data.frame_latency_changed(&window) {
            window.clear_swapchain_texture();
            data.set_frame_latency(&render_device, window.requested_frame_latency());
        }
    }
}

fn present_mode(window: &ExtractedWindow, caps: &wgpu::SurfaceCapabilities) -> wgpu::PresentMode {
    let present_mode = match window.present_mode {
        PresentMode::Fifo => wgpu::PresentMode::Fifo,
        PresentMode::FifoRelaxed => wgpu::PresentMode::FifoRelaxed,
        PresentMode::Mailbox => wgpu::PresentMode::Mailbox,
        PresentMode::Immediate => wgpu::PresentMode::Immediate,
        PresentMode::AutoVsync => wgpu::PresentMode::AutoVsync,
        PresentMode::AutoNoVsync => wgpu::PresentMode::AutoNoVsync,
    };
    let fallbacks = match present_mode {
        wgpu::PresentMode::AutoVsync => {
            &[wgpu::PresentMode::FifoRelaxed, wgpu::PresentMode::Fifo][..]
        }
        wgpu::PresentMode::AutoNoVsync => &[
            wgpu::PresentMode::Immediate,
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::Fifo,
        ][..],
        wgpu::PresentMode::Mailbox => &[
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::Immediate,
            wgpu::PresentMode::Fifo,
        ][..],
        // Always end in FIFO to make sure it's always supported
        x => &[x, wgpu::PresentMode::Fifo][..],
    };
    let new_present_mode = fallbacks
        .iter()
        .copied()
        .find(|fallback| caps.present_modes.contains(fallback))
        .unwrap_or_else(|| {
            unreachable!(
                "Fallback system failed to choose present mode. \
                            This is a bug. Mode: {:?}, Options: {:?}",
                window.present_mode, &caps.present_modes
            );
        });
    if new_present_mode != present_mode && fallbacks.contains(&present_mode) {
        info!("PresentMode {present_mode:?} requested but not available. Falling back to {new_present_mode:?}");
    }
    new_present_mode
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        batching::gpu_preprocessing::GpuPreprocessingSupport,
        camera::{
            CameraMainPassTextureFormats, CameraRenderGraph, ExtractedCamera, SortedCamera,
            SortedCameras,
        },
        render_asset::RenderAssets,
        render_resource::{Texture, TextureId, TextureViewId},
        test_utils::create_dummy_renderer,
        texture::{
            CachedTexture, ColorAttachment, GpuImage, ManualTextureViews, OutputColorAttachment,
            TextureCache,
        },
        view::{
            cleanup_view_targets_for_resize, clear_view_attachments, prepare_view_attachments,
            prepare_view_targets, ExtractedView, MainTargetTextures, Msaa, RetainedViewEntity,
            ViewTarget, ViewTargetAttachments,
        },
    };
    use alloc::sync::Arc;
    use bevy_camera::{
        Camera, CameraMainTextureUsages, ClearColor, ClearColorConfig, RenderTarget,
    };
    use bevy_color::LinearRgba;
    use bevy_ecs::{
        change_detection::Tick,
        entity_disabling::Disabled,
        message::Messages,
        schedule::{Schedule, ScheduleLabel},
    };
    use bevy_extract::MainWorld;
    use bevy_window::{RawHandleWrapper, WindowRef, WindowWrapper};
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use wgpu::rwh::{
        DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
        RawWindowHandle, WebDisplayHandle, WebWindowHandle, WindowHandle,
    };
    use wgpu::{CurrentSurfaceTexture, Extent3d, TextureDescriptor, TextureDimension};

    /// A window handle that is never used to create a surface.
    struct NoSurface;

    impl HasWindowHandle for NoSurface {
        fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
            // SAFETY: the handle is only stored, never dereferenced.
            Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Web(WebWindowHandle::new(1))) })
        }
    }

    impl HasDisplayHandle for NoSurface {
        fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
            // SAFETY: the handle is only stored, never dereferenced.
            Ok(
                unsafe {
                    DisplayHandle::borrow_raw(RawDisplayHandle::Web(WebDisplayHandle::new()))
                },
            )
        }
    }

    /// A render world holding `render_window`, with a main world whose primary window maps to it.
    fn worlds_with_primary_window() -> (World, Entity) {
        let mut render_world = World::new();
        let render_window = render_world.spawn(PrimaryWindow).id();
        let mut main_world = World::new();
        main_world.init_resource::<Messages<WindowClosing>>();
        main_world.spawn((
            Window::default(),
            RawHandleWrapper::new(&WindowWrapper::new(NoSurface)).unwrap(),
            PrimaryWindow,
            RenderEntity::from(render_window),
        ));
        render_world.insert_resource(MainWorld::default());
        **render_world.resource_mut::<MainWorld>() = main_world;
        (render_world, render_window)
    }

    #[derive(Resource, Default)]
    struct Inserts(usize);

    /// Every extraction inserts the primary marker, so its insert observers and change detection
    /// see each frame, as they would with any other extracted component.
    #[test]
    fn every_extraction_inserts_the_primary_marker() {
        use bevy_ecs::{lifecycle::Insert, observer::On};

        let (mut render_world, _) = worlds_with_primary_window();
        render_world.init_resource::<Inserts>();
        render_world.add_observer(
            |_: On<Insert<PrimaryWindow>>, mut inserts: ResMut<Inserts>| {
                inserts.0 += 1;
            },
        );
        let mut schedule = Schedule::default();
        schedule.add_systems(extract_windows);
        schedule.run(&mut render_world);
        schedule.run(&mut render_world);
        assert_eq!(render_world.resource::<Inserts>().0, 2);
    }

    /// A primary marker an earlier command in the same flush removed from the render window is
    /// given back by that flush's extraction.
    #[test]
    fn a_primary_marker_removed_earlier_in_the_same_flush_is_restored() {
        let (mut render_world, render_window) = worlds_with_primary_window();

        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                move |mut commands: Commands| {
                    commands.entity(render_window).remove::<PrimaryWindow>();
                },
                extract_windows,
            )
                .chain_ignore_deferred(),
        );
        schedule.run(&mut render_world);

        assert!(render_world
            .entity(render_window)
            .contains::<PrimaryWindow>());
    }

    fn frame_latency(depth: u32) -> Option<NonZero<u32>> {
        Some(NonZero::new(depth).unwrap())
    }

    /// Extraction follows a live queue depth change, not only the depth the window opened with.
    #[test]
    fn a_live_frame_latency_change_is_extracted() {
        let (mut render_world, render_window) = worlds_with_primary_window();
        let mut schedule = Schedule::default();
        schedule.add_systems(extract_windows);
        schedule.run(&mut render_world);

        let mut main_world = render_world.resource_mut::<MainWorld>();
        let mut windows = main_world.query::<&mut Window>();
        windows
            .single_mut(&mut main_world)
            .unwrap()
            .desired_maximum_frame_latency = frame_latency(1);
        schedule.run(&mut render_world);

        let window = render_world.get::<ExtractedWindow>(render_window).unwrap();
        assert_eq!(window.desired_maximum_frame_latency, frame_latency(1));
        assert!(!window.size_changed && !window.present_mode_changed);
    }

    /// A component registered to hide entities from queries, like `Disabled`.
    #[derive(Component)]
    struct CustomDisabled;

    /// A render world with a window configured for a queue depth of 2.
    struct ConfiguredWindow {
        world: World,
        window: Entity,
        /// Renders to `window`.
        camera: Entity,
        /// Disabled and moved to another window, but still holds a view of an old back buffer.
        retained_camera: Entity,
        /// The number of live texture views at each surface configuration.
        configurations: Arc<Mutex<Vec<usize>>>,
    }

    impl ConfiguredWindow {
        /// The noop backend has no surface capabilities, so it rejects each configuration with an
        /// error, which is where configurations are recorded.
        fn new() -> Self {
            let (instance, adapter, device, _) = create_dummy_renderer();
            let configurations = Arc::new(Mutex::new(Vec::new()));
            let (recorded, reporter) = (configurations.clone(), instance.clone());
            device.wgpu_device().on_uncaptured_error(Arc::new(move |_| {
                recorded.lock().unwrap().push(live_texture_views(&reporter));
            }));

            let handle = RawHandleWrapper::new(&WindowWrapper::new(NoSurface)).unwrap();
            // SAFETY: the noop backend never uses the handles.
            let surface = unsafe {
                instance.create_surface_unsafe(SurfaceTargetUnsafe::RawHandle {
                    raw_display_handle: Some(handle.get_display_handle()),
                    raw_window_handle: handle.get_window_handle(),
                })
            }
            .unwrap();

            let mut world = World::new();
            world.register_disabling_component::<CustomDisabled>();
            let main_window = world.spawn_empty().id();
            let other_main_window = world.spawn_empty().id();
            let output = texture(&device).default_view;
            let window = world
                .spawn((
                    MainEntity::from(main_window),
                    ExtractedWindow {
                        physical_width: 4,
                        physical_height: 4,
                        present_mode: PresentMode::Fifo,
                        desired_maximum_frame_latency: frame_latency(2),
                        swap_chain_texture_view: Some(output.clone()),
                        swap_chain_texture: None,
                        swap_chain_texture_format: Some(FORMAT),
                        swap_chain_texture_view_format: Some(FORMAT),
                        size_changed: false,
                        present_mode_changed: false,
                        alpha_mode: CompositeAlphaMode::Auto,
                        needs_initial_present: false,
                    },
                    handle,
                    SurfaceData {
                        surface: Some(WgpuSurface::new(surface)),
                        recovery: SurfaceRecovery::default(),
                        configuration: SurfaceConfiguration {
                            usage: TextureUsages::RENDER_ATTACHMENT,
                            format: FORMAT,
                            width: 4,
                            height: 4,
                            present_mode: wgpu::PresentMode::Fifo,
                            desired_maximum_frame_latency: 2,
                            alpha_mode: wgpu::CompositeAlphaMode::Auto,
                            view_formats: vec![],
                            color_space: wgpu::SurfaceColorSpace::Auto,
                        },
                        texture_view_format: None,
                        acquire_deferred: false,
                        acquisition_stub: None,
                    },
                ))
                .id();
            let current_camera = world.spawn(camera(&device, main_window, output)).id();
            let old_output = texture(&device).default_view;
            let retained_camera = world
                .spawn((camera(&device, other_main_window, old_output), Disabled))
                .id();
            world.insert_resource(instance);
            world.insert_resource(adapter);
            world.insert_resource(device);
            Self {
                world,
                window,
                camera: current_camera,
                retained_camera,
                configurations,
            }
        }

        fn extracted_window(&mut self) -> Mut<'_, ExtractedWindow> {
            self.world.get_mut(self.window).unwrap()
        }

        fn needs_configuration(&mut self) -> bool {
            self.world
                .run_system_once(need_surface_configuration)
                .unwrap()
        }

        /// Runs the two systems in the order [`ViewPlugin`](crate::view::ViewPlugin) gives them.
        fn configure_surfaces(&mut self) {
            let mut schedule = Schedule::default();
            schedule.add_systems((
                cleanup_view_targets_for_resize.before(create_surfaces),
                create_surfaces.run_if(need_surface_configuration),
            ));
            schedule.run(&mut self.world);
        }

        fn has_output(&self, camera: Entity) -> bool {
            let view_target = self.world.get::<ViewTarget>(camera).unwrap();
            view_target.out_texture().is_some()
        }

        fn main_textures(&self) -> [TextureId; 4] {
            let [a, b] = [self.camera, self.retained_camera]
                .map(|camera| self.world.get::<ViewTarget>(camera).unwrap());
            [
                a.main_texture(),
                a.main_texture_other(),
                b.main_texture(),
                b.main_texture_other(),
            ]
            .map(Texture::id)
        }
    }

    const FORMAT: TextureFormat = TextureFormat::Rgba8UnormSrgb;

    fn live_texture_views(instance: &RenderInstance) -> usize {
        let report = instance.generate_report().unwrap();
        report.hub_report().texture_views.num_allocated
    }

    fn texture(device: &RenderDevice) -> CachedTexture {
        TextureCache::default().get(
            device,
            TextureDescriptor {
                label: None,
                size: Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            },
        )
    }

    /// A camera targeting `main_window`, with main textures of its own and `output` as its output.
    fn camera(device: &RenderDevice, main_window: Entity, output: TextureView) -> impl Bundle {
        let main_texture = Arc::new(AtomicUsize::new(0));
        (
            ExtractedCamera {
                target: RenderTarget::Window(WindowRef::Entity(main_window)).normalize(None),
                physical_viewport_size: None,
                physical_target_size: None,
                viewport: None,
                schedule: Render.intern(),
                order: 0,
                output_mode: default(),
                msaa_writeback: default(),
                clear_color: default(),
                sorted_camera_index_for_target: 0,
                exposure: 1.0,
                hdr: false,
            },
            ViewTarget {
                main_textures: MainTargetTextures {
                    a: ColorAttachment::new(texture(device), None, None, None),
                    b: ColorAttachment::new(texture(device), None, None, None),
                    main_texture: main_texture.clone(),
                },
                main_texture_format: FORMAT,
                main_texture,
                out_texture: Some(OutputColorAttachment::new(output, FORMAT)),
                deferred_output: None,
            },
        )
    }

    fn surface_added(world: &World, window: Entity) -> Tick {
        let window = world.entity(window);
        window.get_change_ticks::<SurfaceData>().unwrap().added
    }

    /// A queue depth change reconfigures the same surface once and keeps the main textures, after
    /// releasing every view of the old swap chain, which DXGI requires.
    #[test]
    fn a_frame_latency_change_reconfigures_the_surface_in_place() {
        let mut test = ConfiguredWindow::new();
        let added = surface_added(&test.world, test.window);
        let main_textures = test.main_textures();
        let instance = test.world.resource::<RenderInstance>().clone();
        assert_eq!(live_texture_views(&instance), main_textures.len() + 2);
        assert!(!test.needs_configuration());

        test.extracted_window().desired_maximum_frame_latency = frame_latency(1);
        assert!(test.needs_configuration());
        test.configure_surfaces();

        // Only the views of the main textures were left when the surface was configured.
        assert_eq!(*test.configurations.lock().unwrap(), [main_textures.len()]);
        assert_eq!(test.main_textures(), main_textures);
        assert!(!test.has_output(test.camera) && !test.has_output(test.retained_camera));
        assert_eq!(surface_added(&test.world, test.window), added);
        assert!(test.extracted_window().swap_chain_texture_view.is_none());
        let surface = test.world.get::<SurfaceData>(test.window).unwrap();
        let configuration = surface.configuration();
        assert_eq!(configuration.desired_maximum_frame_latency, 1);
        assert_eq!((configuration.width, configuration.height), (4, 4));
        assert!(!test.needs_configuration());
    }

    /// No disabling component, built in or registered by an app, hides an output from its release.
    #[test]
    fn a_frame_latency_change_releases_the_outputs_of_disabled_cameras() {
        let mut test = ConfiguredWindow::new();
        let retained_camera = test.retained_camera;
        test.world.entity_mut(test.camera).insert(CustomDisabled);
        test.world
            .entity_mut(retained_camera)
            .insert(CustomDisabled);
        test.extracted_window().desired_maximum_frame_latency = frame_latency(1);
        test.world
            .run_system_once(cleanup_view_targets_for_resize)
            .unwrap();
        assert!(!test.has_output(test.camera));
        assert!(!test.has_output(retained_camera));
    }

    /// A depth change waiting on a minimized window leaves outputs alone until it can be applied.
    #[test]
    fn a_frame_latency_change_of_a_minimized_window_keeps_outputs() {
        let mut test = ConfiguredWindow::new();
        let mut window = test.extracted_window();
        window.desired_maximum_frame_latency = frame_latency(1);
        window.physical_width = 0;
        window.physical_height = 0;
        assert!(!test.needs_configuration());
        test.configure_surfaces();
        assert!(test.has_output(test.camera) && test.has_output(test.retained_camera));
        assert!(test.configurations.lock().unwrap().is_empty());

        let mut window = test.extracted_window();
        window.physical_width = 4;
        window.physical_height = 4;
        test.configure_surfaces();
        assert!(!test.has_output(test.camera) && !test.has_output(test.retained_camera));
        assert_eq!(test.configurations.lock().unwrap().len(), 1);
    }

    /// A same-frame resize must not find a back buffer held by an inactive or removed camera.
    #[test]
    fn camera_extraction_releases_targets_before_surface_configuration() {
        let mut test = ConfiguredWindow::new();
        assert!(test.has_output(test.camera) && test.has_output(test.retained_camera));
        test.extracted_window().size_changed = true;

        let mut main = MainWorld::default();
        main.spawn((
            Camera {
                is_active: false,
                ..default()
            },
            CameraRenderGraph::new(Render),
            RenderEntity::from(test.camera),
        ));
        main.spawn((
            Camera::default(),
            RenderEntity::from(test.retained_camera),
            Disabled,
        ))
        .remove::<Camera>();
        test.world.insert_resource(main);
        test.world.init_resource::<CameraMainPassTextureFormats>();
        test.world.init_resource::<GpuPreprocessingSupport>();
        test.world.init_resource::<ManualTextureViews>();
        test.world.init_resource::<RenderAssets<GpuImage>>();

        test.world.run_system_once(extract_cameras).unwrap();

        assert!(test.needs_configuration());
        for entity in [test.camera, test.retained_camera] {
            let camera = test.world.entity(entity);
            assert!(!camera.contains::<ExtractedCamera>());
            assert!(!camera.contains::<ViewTarget>());
        }
    }

    /// A resize still rebuilds the view target, also when the queue depth changes with it.
    #[test]
    fn a_resize_still_removes_the_view_target() {
        for depth in [2, 1] {
            let mut test = ConfiguredWindow::new();
            let mut window = test.extracted_window();
            window.size_changed = true;
            window.desired_maximum_frame_latency = frame_latency(depth);
            assert!(test.needs_configuration());
            test.world
                .run_system_once(cleanup_view_targets_for_resize)
                .unwrap();
            assert!(!test.world.entity(test.camera).contains::<ViewTarget>());
        }
    }

    /// Counts acquisitions and answers each with `result`.
    #[derive(Clone)]
    pub(super) struct AcquisitionStub {
        count: Arc<AtomicUsize>,
        result: fn() -> CurrentSurfaceTexture,
    }

    impl AcquisitionStub {
        pub(super) fn acquire(&self) -> CurrentSurfaceTexture {
            self.count.fetch_add(1, Ordering::Relaxed);
            (self.result)()
        }
    }

    /// Stands in for the view of an acquired texture, which only a real surface can create.
    #[derive(Resource)]
    struct AcquiredView(TextureView);

    /// What one frame's systems saw of the window and its two cameras.
    #[derive(Resource, Default)]
    struct Seen {
        /// Acquisitions made before `Queue`, before the end of `Prepare` and before `Render`.
        acquisitions: [usize; 3],
        /// The size, format and presence of each camera's output while preparing.
        prepared: Vec<(Option<UVec2>, Option<TextureFormat>, bool)>,
        /// Each camera's output view while rendering.
        rendered: Vec<Option<TextureViewId>>,
    }

    fn count_acquisitions<const PHASE: usize>(
        surface: Single<&SurfaceData>,
        mut seen: ResMut<Seen>,
    ) {
        let stub = surface.acquisition_stub.as_ref().unwrap();
        seen.acquisitions[PHASE] = stub.count.load(Ordering::Relaxed);
    }

    impl ConfiguredWindow {
        /// Adds a second camera on the window and what preparing both of them reads.
        fn with_two_prepared_cameras(result: fn() -> CurrentSurfaceTexture) -> Self {
            let mut test = Self::new();
            let mut surface = test.world.get_mut::<SurfaceData>(test.window).unwrap();
            surface.acquisition_stub = Some(AcquisitionStub {
                count: default(),
                result,
            });
            let device = test.world.resource::<RenderDevice>().clone();
            let main_window = **test.world.get::<MainEntity>(test.window).unwrap();
            test.extracted_window().swap_chain_texture_view = None;
            let second = camera(&device, main_window, texture(&device).default_view);
            let second = test.world.spawn(second).id();
            let mut sorted = SortedCameras::default();
            for (order, entity) in [test.camera, second].into_iter().enumerate() {
                let mut camera = test.world.entity_mut(entity);
                camera
                    .get_mut::<ExtractedCamera>()
                    .unwrap()
                    .physical_target_size = Some(UVec2::new(4, 4));
                camera.insert((
                    ExtractedView {
                        retained_view_entity: RetainedViewEntity::new(entity.into(), None, 0),
                        clip_from_view: default(),
                        world_from_view: default(),
                        clip_from_world: None,
                        target_format: FORMAT,
                        viewport: default(),
                        color_grading: default(),
                        invert_culling: false,
                    },
                    CameraMainTextureUsages::default(),
                    Msaa::Off,
                ));
                sorted.0.push(SortedCamera {
                    entity,
                    order: order as isize,
                    target: RenderTarget::Window(WindowRef::Entity(main_window)).normalize(None),
                    output_mode: default(),
                });
            }
            test.world.insert_resource(sorted);
            test.world.init_resource::<Seen>();
            test.world.init_resource::<ViewTargetAttachments>();
            test.world.init_resource::<ManualTextureViews>();
            test.world.init_resource::<RenderAssets<GpuImage>>();
            test.world.init_resource::<TextureCache>();
            test.world.init_resource::<ClearColor>();
            test
        }

        /// Runs the window and view target systems of one frame in the render schedule's sets.
        fn render_frame(&mut self) -> Seen {
            let mut schedule = Render::base_schedule();
            schedule.add_systems((
                (clear_view_attachments, cleanup_view_targets_for_resize)
                    .in_set(RenderSystems::PrepareViews)
                    .before(create_surfaces),
                create_surfaces
                    .run_if(need_surface_configuration)
                    .before(prepare_windows),
                (
                    prepare_windows,
                    prepare_view_attachments,
                    prepare_view_targets,
                )
                    .chain()
                    .in_set(RenderSystems::PrepareViews),
                deferred_acquisition_systems(),
            ));
            schedule.add_systems((
                count_acquisitions::<0>.in_set(RenderSystems::Queue),
                count_acquisitions::<1>.in_set(RenderSystems::PrepareBindGroups),
                count_acquisitions::<2>.in_set(RenderSystems::Render),
                (|targets: Query<&ViewTarget>, mut seen: ResMut<Seen>| {
                    seen.prepared = targets
                        .iter()
                        .map(|target| {
                            (
                                target.out_texture_size(),
                                target.out_texture_view_format(),
                                target.out_texture().is_some(),
                            )
                        })
                        .collect();
                })
                .in_set(RenderSystems::PrepareBindGroups),
                (|view: Option<Res<AcquiredView>>, mut window: Single<&mut ExtractedWindow>| {
                    if let Some(view) = view {
                        window.swap_chain_texture_view = Some(view.0.clone());
                    }
                })
                .after(acquire_deferred_swap_chains)
                .before(attach_deferred_outputs),
                (|targets: Query<&ViewTarget>, mut seen: ResMut<Seen>| {
                    seen.rendered = targets
                        .iter()
                        .map(|target| target.out_texture().map(TextureView::id))
                        .collect();
                })
                .in_set(RenderSystems::Render),
            ));
            schedule.run(&mut self.world);
            core::mem::take(&mut *self.world.resource_mut::<Seen>())
        }
    }

    const DEFERRED_OUTPUT: (Option<UVec2>, Option<TextureFormat>, bool) =
        (Some(UVec2::new(4, 4)), Some(FORMAT), false);

    /// Two cameras on a window prepare without its texture, then share the one acquired after.
    #[test]
    fn a_deferred_swap_chain_is_acquired_once_after_prepare() {
        let mut test =
            ConfiguredWindow::with_two_prepared_cameras(|| CurrentSurfaceTexture::Occluded);
        test.world.init_resource::<DeferSwapChainAcquisition>();
        let view = texture(test.world.resource::<RenderDevice>()).default_view;
        test.world.insert_resource(AcquiredView(view.clone()));

        let seen = test.render_frame();
        assert_eq!(seen.acquisitions, [0, 0, 1]);
        assert_eq!(seen.prepared, [DEFERRED_OUTPUT; 2]);
        assert_eq!(seen.rendered, [Some(view.id()); 2]);

        // The cameras share one attachment, so only the first to write it clears it.
        let mut targets = test.world.query::<(&ViewTarget, &ExtractedCamera)>();
        let clears = targets
            .iter(&test.world)
            .map(|(target, _)| target.out_texture_color_attachment(Some(LinearRgba::BLACK)))
            .filter(|output| matches!(output.as_ref().unwrap().ops.load, wgpu::LoadOp::Clear(_)))
            .count();
        assert_eq!(clears, 1);
    }

    /// Every failed late acquisition schedules the same repair as an early one and stops the
    /// window's cameras rendering.
    #[test]
    fn a_failed_deferred_acquisition_schedules_repair_and_skips_rendering() {
        bevy_tasks::IoTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        let failures: [(fn() -> CurrentSurfaceTexture, bool, bool); 5] = [
            (|| CurrentSurfaceTexture::Lost, true, true),
            (|| CurrentSurfaceTexture::Outdated, true, false),
            (|| CurrentSurfaceTexture::Validation, true, false),
            (|| CurrentSurfaceTexture::Timeout, false, false),
            (|| CurrentSurfaceTexture::Occluded, false, false),
        ];
        for (failure, configure, recreate) in failures {
            let mut test = ConfiguredWindow::with_two_prepared_cameras(failure);
            test.world.init_resource::<DeferSwapChainAcquisition>();
            let seen = test.render_frame();
            assert_eq!(seen.acquisitions, [0, 0, 1]);
            assert_eq!(seen.prepared, [DEFERRED_OUTPUT; 2]);
            assert!(seen.rendered.is_empty());
            let surface = test.world.get::<SurfaceData>(test.window).unwrap();
            assert_eq!(surface.recovery.needs_configuration(), configure);
            assert_eq!(surface.recovery.needs_recreation(), recreate);
        }
    }

    /// The view of a presented texture, which extraction keeps while the main window is disabled,
    /// is replaced by the late acquisition.
    #[test]
    fn a_deferred_acquisition_replaces_a_stale_view() {
        let mut test =
            ConfiguredWindow::with_two_prepared_cameras(|| CurrentSurfaceTexture::Occluded);
        test.world.init_resource::<DeferSwapChainAcquisition>();
        let device = test.world.resource::<RenderDevice>().clone();
        let view = texture(&device).default_view;
        test.world.insert_resource(AcquiredView(view.clone()));
        let mut window = test.extracted_window();
        window.swap_chain_texture_view = Some(texture(&device).default_view);
        assert!(window.swap_chain_texture.is_none());

        let seen = test.render_frame();
        assert_eq!(seen.rendered, [Some(view.id()); 2]);
        assert_eq!(seen.prepared, [DEFERRED_OUTPUT; 2]);
        assert_eq!(seen.acquisitions, [0, 0, 1]);
    }

    /// The view of a presented texture does not keep cameras rendering when the late acquisition
    /// fails.
    #[test]
    fn a_failed_deferred_acquisition_drops_a_stale_view() {
        let mut test =
            ConfiguredWindow::with_two_prepared_cameras(|| CurrentSurfaceTexture::Occluded);
        test.world.init_resource::<DeferSwapChainAcquisition>();
        let stale = texture(test.world.resource::<RenderDevice>()).default_view;
        let mut window = test.extracted_window();
        window.swap_chain_texture_view = Some(stale);
        assert!(window.swap_chain_texture.is_none());

        let seen = test.render_frame();
        assert!(seen.rendered.is_empty());
        assert!(!test.world.entity(test.camera).contains::<ViewTarget>());
        assert_eq!(seen.prepared, [DEFERRED_OUTPUT; 2]);
        assert_eq!(seen.acquisitions, [0, 0, 1]);
    }

    /// A window disabled before its late acquisition does not acquire twice in a later early frame.
    #[test]
    fn a_skipped_deferred_acquisition_is_not_carried_into_an_early_frame() {
        let mut test =
            ConfiguredWindow::with_two_prepared_cameras(|| CurrentSurfaceTexture::Occluded);
        test.world.init_resource::<DeferSwapChainAcquisition>();
        test.world.run_system_once(prepare_windows).unwrap();
        test.world.entity_mut(test.window).insert(Disabled);
        test.world
            .run_system_once(acquire_deferred_swap_chains)
            .unwrap();

        test.world.entity_mut(test.window).remove::<Disabled>();
        test.world.remove_resource::<DeferSwapChainAcquisition>();
        assert_eq!(test.render_frame().acquisitions, [1, 1, 1]);
    }

    /// A camera that keeps its main texture still renders into it when the window has no texture.
    #[test]
    fn a_failed_deferred_acquisition_keeps_an_uncleared_view_target() {
        let mut test =
            ConfiguredWindow::with_two_prepared_cameras(|| CurrentSurfaceTexture::Occluded);
        test.world.init_resource::<DeferSwapChainAcquisition>();
        let mut camera = test.world.get_mut::<ExtractedCamera>(test.camera).unwrap();
        camera.clear_color = ClearColorConfig::None;
        assert_eq!(test.render_frame().rendered, [None]);
        let target = test.world.get::<ViewTarget>(test.camera).unwrap();
        assert_eq!(target.out_texture_view_format(), None);
    }

    /// Without the opt-in, and for a window being captured, the texture is acquired before the
    /// view targets are prepared.
    #[test]
    fn a_swap_chain_is_acquired_early_by_default_and_for_screenshots() {
        for capture in [false, true] {
            let mut test =
                ConfiguredWindow::with_two_prepared_cameras(|| CurrentSurfaceTexture::Occluded);
            if capture {
                test.world.init_resource::<DeferSwapChainAcquisition>();
                let target = test.world.resource::<SortedCameras>().0[0].target.clone();
                let mut targets = RenderScreenshotTargets::default();
                targets.insert(test.camera, target.unwrap());
                test.world.insert_resource(targets);
            }
            assert_eq!(test.render_frame().acquisitions, [1, 1, 1]);
        }
    }

    /// A queue depth change reconfigures the surface while preparing, before the late acquisition.
    #[test]
    fn a_frame_latency_change_precedes_the_deferred_acquisition() {
        let mut test =
            ConfiguredWindow::with_two_prepared_cameras(|| CurrentSurfaceTexture::Occluded);
        test.world.init_resource::<DeferSwapChainAcquisition>();
        let view = texture(test.world.resource::<RenderDevice>()).default_view;
        test.world.insert_resource(AcquiredView(view.clone()));
        test.extracted_window().desired_maximum_frame_latency = frame_latency(1);

        let seen = test.render_frame();
        assert_eq!(test.configurations.lock().unwrap().len(), 1);
        assert_eq!(seen.acquisitions, [0, 0, 1]);
        assert_eq!(seen.prepared, [DEFERRED_OUTPUT; 2]);
        assert_eq!(seen.rendered, [Some(view.id()); 2]);
        let surface = test.world.get::<SurfaceData>(test.window).unwrap();
        assert_eq!(surface.configuration().desired_maximum_frame_latency, 1);
    }
}
