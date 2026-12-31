#[cfg(not(target_os = "windows"))]
use crate::renderer::wgpu_wrapper;
use crate::sync_world::{MainEntity, RenderEntity, SyncToRenderWorld};
use crate::{
    camera::extract_cameras, renderer::RenderQueue,
    view::display_target::prepare_view_display_targets,
};
use crate::{
    render_resource::{SurfaceTexture, TextureView},
    renderer::{RenderAdapter, RenderDevice, RenderInstance},
    Extract, ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems,
};
use bevy_app::{App, Plugin};
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::ScheduleConfigs;
use bevy_ecs::system::{RunSystemOnce, ScheduleSystem};
use bevy_log::{debug, info, info_once, warn, warn_once};
use bevy_math::UVec2;
use bevy_utils::default;
use bevy_window::{
    CompositeAlphaMode, DisplayTarget, PresentMode, PrimaryWindow, RawHandleWrapper,
    SurfaceColorSpace, SurfaceColorSpaces, Window, WindowClosing, WindowSurfaceColorSpaces,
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
                .add_systems(
                    ExtractSchedule,
                    (
                        extract_windows.before(extract_cameras),
                        write_back_surface_color_spaces.after(extract_windows),
                    ),
                )
                .add_systems(
                    Render,
                    create_surfaces
                        .run_if(need_surface_configuration)
                        .before(prepare_windows),
                )
                .add_systems(
                    Render,
                    (prepare_windows, prepare_view_display_targets)
                        .chain()
                        .in_set(RenderSystems::PrepareViews),
                )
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
/// instead of in [`RenderSystems::PrepareViews`], so preparing and queuing the frame overlap the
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
    /// Under an HDR color space it equals the surface format, with no sRGB
    /// view.
    pub swap_chain_texture_view_format: Option<TextureFormat>,
    pub size_changed: bool,
    pub present_mode_changed: bool,
    pub alpha_mode: CompositeAlphaMode,
    /// Whether the window has [`Window::transparent`] set.
    pub transparent: bool,
    /// The window's requested [`DisplayTarget`].
    pub display_target: DisplayTarget,
    /// Whether [`DisplayTarget::hdr`] or [`DisplayTarget::color_space_override`]
    /// changed, so the surface must be renegotiated. A luminance change does
    /// not reconfigure the surface.
    pub color_space_request_changed: bool,
    /// The [`SurfaceColorSpace`] the configured surface uses. `None` until
    /// [`create_surfaces`] has configured the surface.
    pub resolved_color_space: Option<SurfaceColorSpace>,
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
        self.desired_maximum_frame_latency.map_or(2, NonZero::get)
    }

    /// Releases both retained handles before configuring or replacing a surface.
    fn clear_swapchain_texture(&mut self) {
        self.swap_chain_texture_view = None;
        self.swap_chain_texture = None;
    }

    /// Restores an acquired image for reuse by the scheduled render path.
    pub fn restore_direct_swapchain(&mut self, frame: SurfaceTexture, surface: &SurfaceData) {
        self.swap_chain_texture_format = Some(surface.configuration.format);
        // `add_srgb_suffix` would give an sRGB view to a non-sRGB format an HDR
        // negotiation chose.
        self.swap_chain_texture_view_format = Some(
            surface
                .texture_view_format
                .unwrap_or_else(|| frame.texture.format()),
        );
        let texture_view_descriptor = TextureViewDescriptor {
            format: self.swap_chain_texture_view_format,
            ..default()
        };
        self.swap_chain_texture_view = Some(TextureView::from(
            frame.texture.create_view(&texture_view_descriptor),
        ));
        self.swap_chain_texture = Some(frame);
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
    windows: Extract<
        Query<(
            RenderEntity,
            &Window,
            Option<&DisplayTarget>,
            &RawHandleWrapper,
            Has<PrimaryWindow>,
        )>,
    >,
    mut removed: Extract<RemovedComponents<RawHandleWrapper>>,
    mut removed_primary: Extract<RemovedComponents<PrimaryWindow>>,
    mapper: Extract<Query<&RenderEntity>>,
) {
    for (render_entity, window, display_target, handle, is_primary) in windows.iter() {
        // A required component can still be removed. Fall back to the default
        // rather than drop the window.
        let display_target = display_target.copied().unwrap_or_default();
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
                    transparent: window.transparent,
                    display_target,
                    color_space_request_changed: false,
                    resolved_color_space: None,
                    needs_initial_present: true,
                },
                handle.clone(),
            ));
            continue;
        };

        // A suspended window can miss several frames of surface configuration.
        extracted_window.color_space_request_changed |=
            color_space_request_changed(&extracted_window.display_target, &display_target);
        extracted_window.display_target = display_target;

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

/// Returns `true` if the change from `previous` to `current` needs a surface
/// renegotiation: [`DisplayTarget::hdr`] or
/// [`DisplayTarget::color_space_override`] differ. A luminance change does
/// not.
fn color_space_request_changed(previous: &DisplayTarget, current: &DisplayTarget) -> bool {
    previous.hdr != current.hdr || previous.color_space_override != current.color_space_override
}

/// Inserts `value` only if it differs from the current component, so change
/// detection fires only on real changes. Does nothing if `entity` is gone.
fn insert_on_change<C: Component + PartialEq>(
    main_world: &mut MainWorld,
    entity: Entity,
    value: C,
) {
    let Ok(mut entity_mut) = main_world.get_entity_mut(entity) else {
        return;
    };
    if entity_mut.get::<C>() != Some(&value) {
        entity_mut.insert(value);
    }
}

/// Writes each window's [`WindowSurfaceColorSpaces`] back to the main world.
///
/// It runs during extraction, so the main world sees the previous frame's
/// result.
fn write_back_surface_color_spaces(
    mut main_world: ResMut<MainWorld>,
    windows: Query<(MainEntity, &SurfaceData)>,
) {
    for (entity, surface_data) in windows.iter() {
        insert_on_change(
            &mut main_world,
            entity,
            WindowSurfaceColorSpaces {
                resolved: surface_data.resolved_color_space,
                supported: surface_data.supported_color_spaces,
            },
        );
    }
}

#[cfg(not(target_os = "windows"))]
wgpu_wrapper!(struct WgpuSurface(wgpu::Surface<'static>));

#[cfg(target_os = "windows")]
type WgpuSurface = alloc::sync::Arc<crate::renderer::PresentSurface>;

/// Bind the native window lifetime to the swap chain when presentation can outlive extraction.
fn wrap_surface(surface: wgpu::Surface<'static>, _handle: &RawHandleWrapper) -> WgpuSurface {
    #[cfg(target_os = "windows")]
    {
        WgpuSurface::new(crate::renderer::PresentSurface::new(surface, _handle))
    }
    #[cfg(not(target_os = "windows"))]
    WgpuSurface::new(surface)
}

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
    /// Supplies capabilities for tests on the incompatible noop surface.
    #[cfg(test)]
    capabilities_stub: Option<fn() -> wgpu::SurfaceCapabilities>,
    /// The [`SurfaceColorSpace`] the surface is configured for.
    resolved_color_space: SurfaceColorSpace,
    /// The color spaces the surface can provide, refreshed by
    /// [`SurfaceData::renegotiate`] whenever the surface is reconfigured.
    supported_color_spaces: SurfaceColorSpaces,
}

impl SurfaceData {
    /// The output views get once this frame's deferred texture is acquired.
    pub(super) fn deferred_output(&self) -> Option<DeferredOutput> {
        self.acquire_deferred.then(|| DeferredOutput {
            size: UVec2::new(self.configuration.width, self.configuration.height),
            view_format: self.output_format(),
        })
    }

    /// Retire a dispatched frame without acquiring another drawable.
    #[cfg(target_os = "windows")]
    pub(crate) fn wait_for_present(&self) {
        if let Some(owner) = &self.surface {
            owner.wait_for_present();
        }
    }

    /// The window's surface, for capability and display queries.
    /// Returns no surface while a failed recreation is waiting to be retried.
    pub fn surface(&self) -> Option<&wgpu::Surface<'static>> {
        #[cfg(target_os = "windows")]
        {
            self.wait_for_present();
            self.surface.as_ref().map(|owner| &owner.surface)
        }
        #[cfg(not(target_os = "windows"))]
        self.surface.as_deref()
    }

    /// Acquires an image for direct rendering, leaving presentation to the caller.
    pub fn try_acquire_direct_swapchain(
        &mut self,
        window: &mut ExtractedWindow,
        render_device: &RenderDevice,
    ) -> Option<SurfaceTexture> {
        self.acquire_deferred = false;
        if self.surface.is_none() || self.requires_configuration(window) {
            window.clear_swapchain_texture();
            return None;
        }
        match self.acquire_texture(window, render_device) {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Some(self.wrap_texture(frame)),
            _ => None,
        }
    }

    /// Records recovery state before either rendering path consumes the result.
    fn acquire_texture(
        &mut self,
        window: &mut ExtractedWindow,
        render_device: &RenderDevice,
    ) -> wgpu::CurrentSurfaceTexture {
        // Extraction can leave a presented texture's view behind while a window is disabled.
        window.clear_swapchain_texture();
        // Acquisition already reports Validation in its result. Capture that error here so
        // the uncaptured-error handler does not stop rendering before repair can run.
        // Dropping the guard pops it without waiting on a GPU or browser promise.
        let validation = render_device
            .wgpu_device()
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let result = self.current_texture();
        drop(validation);
        self.recovery.observe(&result);
        result
    }

    /// Retains the native window until the frame tail presents the image.
    fn wrap_texture(&self, frame: wgpu::SurfaceTexture) -> SurfaceTexture {
        let frame = SurfaceTexture::from(frame);
        #[cfg(target_os = "windows")]
        let frame = {
            let mut frame = frame;
            // Inline frames also retain the native window until the tail presents.
            frame.presenter = self
                .surface
                .clone()
                .map(|owner| (owner, low_latency_mode(self.configuration.present_mode)));
            frame
        };
        frame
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

    /// Whether `window` requests a queue depth other than the configured one. Compares requests,
    /// so a depth wgpu clamps is not configured again every frame.
    pub(super) fn frame_latency_changed(&self, window: &ExtractedWindow) -> bool {
        self.configuration.desired_maximum_frame_latency != window.requested_frame_latency()
    }

    /// Queries the current surface after any pending replacement.
    fn capabilities(&self, adapter: &RenderAdapter) -> wgpu::SurfaceCapabilities {
        #[cfg(test)]
        if let Some(caps) = self.capabilities_stub {
            return caps();
        }
        self.surface().unwrap().get_capabilities(adapter)
    }

    /// Whether configuration must release every outstanding output view first.
    pub fn requires_configuration(&self, window: &ExtractedWindow) -> bool {
        window.size_changed
            || window.present_mode_changed
            || window.color_space_request_changed
            || self.needs_reconfiguration()
            || self.frame_latency_changed(window)
    }

    /// The negotiated output format, including the sRGB view only for SDR.
    pub fn output_format(&self) -> TextureFormat {
        self.texture_view_format
            .unwrap_or(self.configuration.format)
    }

    fn apply_negotiated(&mut self, negotiated: NegotiatedSurface) {
        self.configuration.format = negotiated.format;
        self.configuration.color_space = negotiated.color_space;
        self.texture_view_format = negotiated.texture_view_format();
        self.configuration.view_formats = Vec::from_iter(self.texture_view_format);
        self.resolved_color_space = negotiated.resolved;
    }

    /// Refreshes the supported color spaces from `caps` and renegotiates the
    /// surface when needed. Returns `true` if the negotiation ran.
    ///
    /// It runs when `request_changed`, when the set of supported color spaces
    /// differs from the last configuration, or when `caps` stops listing the
    /// configured color space for the configured format. The capabilities
    /// change at runtime when the OS HDR setting changes. Configuring a lost
    /// color space again fails wgpu validation with
    /// `ConfigureSurfaceError::UnsupportedColorSpace`. The negotiation resolves
    /// `display_target` again, so with [`DisplayTarget::hdr`] the surface moves
    /// to the best supported color space in both directions: down to the next
    /// best when one is lost, and up when a better one appears.
    fn renegotiate(
        &mut self,
        caps: &wgpu::SurfaceCapabilities,
        display_target: &DisplayTarget,
        request_changed: bool,
    ) -> bool {
        let supported = supported_color_spaces(caps);
        let supported_changed = supported != self.supported_color_spaces;
        self.supported_color_spaces = supported;
        let lost = color_space_lost(
            caps,
            self.configuration.format,
            self.configuration.color_space,
        );
        if !(request_changed || supported_changed || lost) {
            return false;
        }
        if lost {
            warn_once!(
                "Surface color space {:?} is not supported for {:?} any more. The OS HDR \
                setting may have changed. Renegotiating the surface.",
                self.configuration.color_space,
                self.configuration.format
            );
        } else if supported_changed {
            info!(
                "Surface color spaces changed to {supported:?}. The OS HDR setting may have \
                changed. Renegotiating the surface."
            );
        }
        self.apply_negotiated(negotiate_surface_format(caps, display_target));
        true
    }
}

/// Auto formats are listed separately from explicit color space capabilities.
fn color_space_lost(
    caps: &wgpu::SurfaceCapabilities,
    format: TextureFormat,
    color_space: wgpu::SurfaceColorSpace,
) -> bool {
    match color_space.to_color_spaces() {
        Some(flag) => !caps.color_spaces(format).contains(flag),
        None => !caps.formats.contains(&format),
    }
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
            // Minimized windows skip create_surfaces and may not acquire again.
            #[cfg(target_os = "windows")]
            if let Some(data) = &maybe_surface_data {
                data.wait_for_present();
            }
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
        if window.has_swapchain_texture()
            && !window.size_changed
            && !window.present_mode_changed
            && !window.color_space_request_changed
        {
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
            window.swap_chain_texture_view_format = Some(surface_data.output_format());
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

    let result = surface_data.acquire_texture(window, render_device);
    match result {
        wgpu::CurrentSurfaceTexture::Success(surface_texture)
        | wgpu::CurrentSurfaceTexture::Suboptimal(surface_texture) => {
            window
                .restore_direct_swapchain(surface_data.wrap_texture(surface_texture), surface_data);
        }
        #[cfg(target_os = "linux")]
        wgpu::CurrentSurfaceTexture::Timeout if may_erroneously_timeout() => {
            bevy_log::trace!(
                "Couldn't get swap chain texture. This is probably a quirk \
                    of your Linux GPU driver, so it can be safely ignored."
            );
        }
        result @ (wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Validation) => {
            // Recovery runs next frame, after attachments and camera outputs are released.
            warn!("Surface acquisition failed; scheduling repair: {result:?}");
        }
        wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Occluded => {}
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
            && surface.is_none_or(|surface| surface.requires_configuration(window))
        {
            return true;
        }
    }
    false
}

/// The format and color space [`negotiate_surface_format`] chose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NegotiatedSurface {
    format: TextureFormat,
    /// [`wgpu::SurfaceColorSpace::Auto`], or a color space the surface
    /// supports for `format`. Anything else fails wgpu validation.
    color_space: wgpu::SurfaceColorSpace,
    /// The color space the surface presents in.
    resolved: SurfaceColorSpace,
}

impl NegotiatedSurface {
    /// The sRGB view format to render through, or `None` to use the texture as
    /// is.
    ///
    /// Only SDR sRGB gets an sRGB view. An HDR negotiation can choose an
    /// 8-bit format. Values written to it must already be encoded for its
    /// color space, and an sRGB view would encode them again.
    fn texture_view_format(&self) -> Option<TextureFormat> {
        let view_format = self.format.add_srgb_suffix();
        (self.resolved == SurfaceColorSpace::Srgb && view_format != self.format)
            .then_some(view_format)
    }
}

/// The HDR color spaces Bevy tries for [`DisplayTarget::hdr`], best first.
///
/// PQ is the HDR10 signal every HDR display decodes. Linear scRGB is the
/// desktop compositor path. Extended sRGB and extended Display P3 are the
/// web path.
const HDR_PREFERENCE: [SurfaceColorSpace; 4] = [
    SurfaceColorSpace::Pq,
    SurfaceColorSpace::ScRgbLinear,
    SurfaceColorSpace::ExtendedSrgb,
    SurfaceColorSpace::ExtendedDisplayP3,
];

/// Returns the wgpu color space of an HDR `color_space`, and the
/// capabilities flag that reports it.
///
/// [`SurfaceColorSpace::Srgb`] is not an explicit color space: the SDR path
/// configures the surface with [`wgpu::SurfaceColorSpace::Auto`].
fn hdr_color_space(
    color_space: SurfaceColorSpace,
) -> Option<(wgpu::SurfaceColorSpace, wgpu::SurfaceColorSpaces)> {
    let wgpu_color_space = match color_space {
        SurfaceColorSpace::Srgb => return None,
        SurfaceColorSpace::ScRgbLinear => wgpu::SurfaceColorSpace::ExtendedSrgbLinear,
        SurfaceColorSpace::Pq => wgpu::SurfaceColorSpace::Bt2100Pq,
        SurfaceColorSpace::ExtendedSrgb => wgpu::SurfaceColorSpace::ExtendedSrgb,
        SurfaceColorSpace::ExtendedDisplayP3 => wgpu::SurfaceColorSpace::ExtendedDisplayP3,
    };
    let flag = wgpu_color_space
        .to_color_spaces()
        .expect("every explicit surface color space has a capabilities flag");
    Some((wgpu_color_space, flag))
}

/// Returns the first of `preferred` that supports `flag`, else the first
/// non-sRGB format in `caps` that does.
///
/// Values in an HDR color space are already encoded for it, so the format
/// must not add sRGB encoding on write.
fn first_format_in(
    caps: &wgpu::SurfaceCapabilities,
    flag: wgpu::SurfaceColorSpaces,
    preferred: &[TextureFormat],
) -> Option<TextureFormat> {
    let preferred = preferred
        .iter()
        .copied()
        .filter(|&format| caps.color_spaces(format).contains(flag));
    let any = caps
        .format_capabilities
        .iter()
        .filter(|fc| fc.color_spaces.contains(flag) && !fc.format.has_srgb_suffix())
        .map(|fc| fc.format);
    preferred.chain(any).next()
}

/// Negotiates a surface in `color_space`, if `caps` supports it.
///
/// [`SurfaceColorSpace::Srgb`] takes the first sRGB format in `caps.formats`,
/// else the first format there, with [`wgpu::SurfaceColorSpace::Auto`]. It
/// is `None` only when `caps.formats` is empty.
///
/// [`SurfaceColorSpace::Pq`] prefers `Rgb10a2Unorm`, then `Rgba16Float`,
/// then any format that supports it. wgpu documents `Rgb10a2Unorm` as the
/// typical format for HDR10. [`SurfaceColorSpace::ScRgbLinear`] needs float
/// precision, so only `Rgba16Float` is tried. The extended sRGB color spaces
/// prefer `Rgba16Float`, then any format that supports them.
fn negotiate_color_space(
    caps: &wgpu::SurfaceCapabilities,
    color_space: SurfaceColorSpace,
) -> Option<NegotiatedSurface> {
    let Some((wgpu_color_space, flag)) = hdr_color_space(color_space) else {
        // Rgba8UnormSrgb and Bgra8UnormSrgb are the only sRGB formats wgpu
        // exposes that we can use for surfaces.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|format| {
                matches!(
                    format,
                    TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb
                )
            })
            .or_else(|| caps.formats.first().copied())?;
        return Some(NegotiatedSurface {
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            resolved: SurfaceColorSpace::Srgb,
        });
    };
    let preferred: &[TextureFormat] = match color_space {
        SurfaceColorSpace::Pq => &[TextureFormat::Rgb10a2Unorm, TextureFormat::Rgba16Float],
        SurfaceColorSpace::ScRgbLinear => {
            return caps
                .color_spaces(TextureFormat::Rgba16Float)
                .contains(flag)
                .then_some(NegotiatedSurface {
                    format: TextureFormat::Rgba16Float,
                    color_space: wgpu_color_space,
                    resolved: color_space,
                });
        }
        _ => &[TextureFormat::Rgba16Float],
    };
    first_format_in(caps, flag, preferred).map(|format| NegotiatedSurface {
        format,
        color_space: wgpu_color_space,
        resolved: color_space,
    })
}

/// Returns the [`SurfaceColorSpace`]s a surface with these capabilities can
/// provide. [`SurfaceColorSpace::Srgb`] is included when the surface has a
/// format for [`wgpu::SurfaceColorSpace::Auto`].
fn supported_color_spaces(caps: &wgpu::SurfaceCapabilities) -> SurfaceColorSpaces {
    core::iter::once(SurfaceColorSpace::Srgb)
        .chain(HDR_PREFERENCE)
        .filter(|&color_space| negotiate_color_space(caps, color_space).is_some())
        .fold(SurfaceColorSpaces::EMPTY, SurfaceColorSpaces::with)
}

/// Resolves the [`SurfaceColorSpace`] for a [`DisplayTarget`] against what
/// the surface supports.
///
/// [`DisplayTarget::color_space_override`] wins: the surface uses it when it
/// supports it, else SDR sRGB with a warning. Otherwise
/// [`DisplayTarget::hdr`] takes the first entry of [`HDR_PREFERENCE`] the
/// surface supports, else SDR sRGB. Without either, SDR sRGB.
fn resolve_color_space(
    caps: &wgpu::SurfaceCapabilities,
    display_target: &DisplayTarget,
) -> SurfaceColorSpace {
    if let Some(requested) = display_target.color_space_override {
        if !requested.is_hdr() || negotiate_color_space(caps, requested).is_some() {
            return requested;
        }
        warn_once!(
            "DisplayTarget::color_space_override requests {requested:?}, but this surface \
            does not support it. The OS HDR setting may be off, or the backend may not \
            support it. Using SDR sRGB."
        );
        return SurfaceColorSpace::Srgb;
    }
    if display_target.hdr {
        if let Some(color_space) = HDR_PREFERENCE
            .into_iter()
            .find(|&color_space| negotiate_color_space(caps, color_space).is_some())
        {
            return color_space;
        }
        info_once!(
            "DisplayTarget::hdr is set, but this surface has no HDR color space. Using SDR \
            sRGB."
        );
    }
    SurfaceColorSpace::Srgb
}

/// Chooses the format and color space for a window surface from its
/// [`DisplayTarget`].
///
/// [`resolve_color_space`] picks the color space. For
/// [`DisplayTarget::hdr`] that is Bevy's choice, in the order of
/// [`HDR_PREFERENCE`]: PQ, then linear scRGB, then extended sRGB, then
/// extended Display P3. The surface is renegotiated when the color spaces it
/// supports change at runtime, so with `hdr` the output moves to the best
/// supported color space in both directions. [`negotiate_color_space`] picks
/// the format.
///
/// When an HDR request resolves to SDR sRGB but the surface lists no format
/// for [`wgpu::SurfaceColorSpace::Auto`], which wgpu documents some drivers
/// do in OS HDR mode, the first HDR color space the surface supports is used
/// instead, with a warning. Configuring those surfaces with `Auto` fails
/// validation.
///
/// # Panics
///
/// Panics if the surface offers no format for the request: no format at all,
/// or no format for `Auto` when the request is not HDR.
fn negotiate_surface_format(
    caps: &wgpu::SurfaceCapabilities,
    display_target: &DisplayTarget,
) -> NegotiatedSurface {
    let color_space = resolve_color_space(caps, display_target);
    if let Some(negotiated) = negotiate_color_space(caps, color_space) {
        return negotiated;
    }
    let requested_hdr = display_target.hdr
        || display_target
            .color_space_override
            .is_some_and(|requested| requested.is_hdr());
    if !requested_hdr {
        panic!("No supported formats for surface");
    }
    let negotiated = HDR_PREFERENCE
        .into_iter()
        .find_map(|color_space| negotiate_color_space(caps, color_space))
        .expect("No supported formats for surface");
    warn_once!(
        "This surface has no format that works with the default color space. Using {:?} \
        in the {:?} color space.",
        negotiated.format,
        negotiated.resolved
    );
    negotiated
}

/// Use the negotiated mode so FIFO fallbacks retain their usual buffering.
fn low_latency_mode(mode: wgpu::PresentMode) -> bool {
    matches!(
        mode,
        wgpu::PresentMode::Immediate | wgpu::PresentMode::Mailbox
    )
}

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
            let Some(present_mode) = present_mode(&window, &caps) else {
                // No SurfaceData yet, so creation will be retried on the next drawable frame.
                continue;
            };
            if window.transparent && caps.alpha_modes == [wgpu::CompositeAlphaMode::Opaque] {
                warn!(
                    "Window {entity} has `transparent: true`, but its surface only supports \
                    opaque presentation, so it will not be transparent. With the Vulkan \
                    backend on Windows, set `WgpuSettings::vulkan_swapchain_kind` to \
                    `VulkanSwapchainKind::DxgiFromVisual`."
                );
            }
            let negotiated = negotiate_surface_format(&caps, &window.display_target);
            let supported_color_spaces = supported_color_spaces(&caps);
            let texture_view_format = negotiated.texture_view_format();
            let configuration = SurfaceConfiguration {
                format: negotiated.format,
                color_space: negotiated.color_space,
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
                view_formats: Vec::from_iter(texture_view_format),
            };

            render_device.configure_surface(&surface, &configuration);

            // `SurfaceData` is inserted through commands, so systems later this
            // frame read the color space from the window.
            window.color_space_request_changed = false;
            window.resolved_color_space = Some(negotiated.resolved);
            commands.entity(entity).insert(SurfaceData {
                surface: Some(wrap_surface(surface, handle)),
                recovery: SurfaceRecovery::default(),
                configuration,
                texture_view_format,
                resolved_color_space: negotiated.resolved,
                supported_color_spaces,
                acquire_deferred: false,
                #[cfg(test)]
                acquisition_stub: None,
                #[cfg(test)]
                capabilities_stub: None,
            });
            continue;
        };

        if data.requires_configuration(&window) {
            // A lost swap chain is replaced before the next surface() access.
            #[cfg(target_os = "windows")]
            data.wait_for_present();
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
                    .map(|surface| wrap_surface(surface, handle))
                });
                if let Err(error) = result {
                    warn!("Couldn't recreate window surface: {error}");
                    continue;
                }
            }
            let caps = data.capabilities(&render_adapter);
            let Some(present_mode) = present_mode(&window, &caps) else {
                data.recovery.capability_query_failed();
                continue;
            };
            data.configuration.width = window.physical_width;
            data.configuration.height = window.physical_height;
            data.configuration.desired_maximum_frame_latency = window.requested_frame_latency();
            data.configuration.present_mode = present_mode;
            let renegotiate = window.color_space_request_changed || data.needs_reconfiguration();
            data.renegotiate(&caps, &window.display_target, renegotiate);
            render_device.configure_surface(data.surface().unwrap(), &data.configuration);
            data.recovery.configured();
            window.color_space_request_changed = false;
        }

        window.resolved_color_space = Some(data.resolved_color_space);
    }
}

/// Returns no mode when wgpu reports empty capabilities after a failed query.
fn present_mode(
    window: &ExtractedWindow,
    caps: &wgpu::SurfaceCapabilities,
) -> Option<wgpu::PresentMode> {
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
        .find(|fallback| caps.present_modes.contains(fallback))?;
    if new_present_mode != present_mode && fallbacks.contains(&present_mode) {
        info!("PresentMode {present_mode:?} requested but not available. Falling back to {new_present_mode:?}");
    }
    Some(new_present_mode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{SurfaceColorSpaces as Flags, SurfaceFormatCapabilities};

    fn fc(format: TextureFormat, color_spaces: Flags) -> SurfaceFormatCapabilities {
        SurfaceFormatCapabilities {
            format,
            color_spaces,
        }
    }

    fn caps(
        formats: Vec<TextureFormat>,
        format_capabilities: Vec<SurfaceFormatCapabilities>,
    ) -> wgpu::SurfaceCapabilities {
        wgpu::SurfaceCapabilities {
            formats,
            format_capabilities,
            present_modes: vec![wgpu::PresentMode::Fifo],
            ..Default::default()
        }
    }

    /// [`negotiate_surface_format`] for `DisplayTarget { hdr: true }`.
    fn negotiate_hdr(caps: &wgpu::SurfaceCapabilities) -> NegotiatedSurface {
        negotiate_surface_format(
            caps,
            &DisplayTarget {
                hdr: true,
                ..Default::default()
            },
        )
    }

    /// [`negotiate_surface_format`] with `color_space_override` set.
    fn negotiate_override(
        caps: &wgpu::SurfaceCapabilities,
        color_space: SurfaceColorSpace,
    ) -> NegotiatedSurface {
        negotiate_surface_format(
            caps,
            &DisplayTarget {
                color_space_override: Some(color_space),
                ..Default::default()
            },
        )
    }

    /// A Metal-like HDR-capable surface.
    fn metal_like() -> wgpu::SurfaceCapabilities {
        caps(
            vec![
                TextureFormat::Bgra8UnormSrgb,
                TextureFormat::Bgra8Unorm,
                TextureFormat::Rgba16Float,
                TextureFormat::Rgb10a2Unorm,
            ],
            vec![
                fc(
                    TextureFormat::Bgra8UnormSrgb,
                    Flags::SRGB | Flags::DISPLAY_P3,
                ),
                fc(TextureFormat::Bgra8Unorm, Flags::SRGB | Flags::DISPLAY_P3),
                fc(
                    TextureFormat::Rgba16Float,
                    Flags::SRGB
                        | Flags::DISPLAY_P3
                        | Flags::EXTENDED_SRGB_LINEAR
                        | Flags::EXTENDED_SRGB
                        | Flags::EXTENDED_DISPLAY_P3
                        | Flags::BT2100_PQ
                        | Flags::BT2100_HLG,
                ),
                fc(
                    TextureFormat::Rgb10a2Unorm,
                    Flags::SRGB | Flags::DISPLAY_P3 | Flags::BT2100_PQ | Flags::BT2100_HLG,
                ),
            ],
        )
    }

    /// A browser WebGPU-like surface on an HDR display. `Rgba16Float` supports
    /// the encoded extended sRGB and Display P3 color spaces, but no linear
    /// scRGB and no HDR10.
    fn web_like() -> wgpu::SurfaceCapabilities {
        caps(
            vec![TextureFormat::Bgra8UnormSrgb, TextureFormat::Rgba16Float],
            vec![
                fc(
                    TextureFormat::Bgra8UnormSrgb,
                    Flags::SRGB | Flags::DISPLAY_P3,
                ),
                fc(
                    TextureFormat::Rgba16Float,
                    Flags::SRGB
                        | Flags::DISPLAY_P3
                        | Flags::EXTENDED_SRGB
                        | Flags::EXTENDED_DISPLAY_P3,
                ),
            ],
        )
    }

    /// A Vulkan-like surface on an HDR display. `Rgb10a2Unorm` supports only
    /// HDR color spaces, so it is absent from `formats`.
    fn vulkan_hdr_like() -> wgpu::SurfaceCapabilities {
        caps(
            vec![
                TextureFormat::Bgra8UnormSrgb,
                TextureFormat::Bgra8Unorm,
                TextureFormat::Rgba16Float,
            ],
            vec![
                fc(TextureFormat::Bgra8UnormSrgb, Flags::SRGB),
                fc(TextureFormat::Bgra8Unorm, Flags::SRGB),
                fc(TextureFormat::Rgba16Float, Flags::EXTENDED_SRGB_LINEAR),
                fc(
                    TextureFormat::Rgb10a2Unorm,
                    Flags::BT2100_PQ | Flags::BT2100_HLG,
                ),
            ],
        )
    }

    /// A surface with scRGB but no HDR10.
    fn scrgb_only() -> wgpu::SurfaceCapabilities {
        caps(
            vec![TextureFormat::Bgra8UnormSrgb, TextureFormat::Rgba16Float],
            vec![
                fc(TextureFormat::Bgra8UnormSrgb, Flags::SRGB),
                fc(TextureFormat::Rgba16Float, Flags::EXTENDED_SRGB_LINEAR),
            ],
        )
    }

    /// A surface whose only HDR color space is extended Display P3.
    fn extended_p3_only() -> wgpu::SurfaceCapabilities {
        caps(
            vec![TextureFormat::Bgra8UnormSrgb, TextureFormat::Rgba16Float],
            vec![
                fc(TextureFormat::Bgra8UnormSrgb, Flags::SRGB),
                fc(TextureFormat::Rgba16Float, Flags::EXTENDED_DISPLAY_P3),
            ],
        )
    }

    /// A surface with no HDR color spaces.
    fn sdr_only() -> wgpu::SurfaceCapabilities {
        caps(
            vec![TextureFormat::Bgra8UnormSrgb, TextureFormat::Bgra8Unorm],
            vec![
                fc(TextureFormat::Bgra8UnormSrgb, Flags::SRGB),
                fc(TextureFormat::Bgra8Unorm, Flags::SRGB),
            ],
        )
    }

    fn sdr(format: TextureFormat) -> NegotiatedSurface {
        NegotiatedSurface {
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            resolved: SurfaceColorSpace::Srgb,
        }
    }

    fn pq(format: TextureFormat) -> NegotiatedSurface {
        NegotiatedSurface {
            format,
            color_space: wgpu::SurfaceColorSpace::Bt2100Pq,
            resolved: SurfaceColorSpace::Pq,
        }
    }

    const SCRGB_LINEAR: NegotiatedSurface = NegotiatedSurface {
        format: TextureFormat::Rgba16Float,
        color_space: wgpu::SurfaceColorSpace::ExtendedSrgbLinear,
        resolved: SurfaceColorSpace::ScRgbLinear,
    };

    const EXTENDED_SRGB: NegotiatedSurface = NegotiatedSurface {
        format: TextureFormat::Rgba16Float,
        color_space: wgpu::SurfaceColorSpace::ExtendedSrgb,
        resolved: SurfaceColorSpace::ExtendedSrgb,
    };

    const EXTENDED_P3: NegotiatedSurface = NegotiatedSurface {
        format: TextureFormat::Rgba16Float,
        color_space: wgpu::SurfaceColorSpace::ExtendedDisplayP3,
        resolved: SurfaceColorSpace::ExtendedDisplayP3,
    };

    #[test]
    fn default_selects_an_srgb_format_with_auto() {
        let default = DisplayTarget::default();
        assert_eq!(
            negotiate_surface_format(&metal_like(), &default),
            sdr(TextureFormat::Bgra8UnormSrgb)
        );
        assert_eq!(
            negotiate_surface_format(&sdr_only(), &default),
            sdr(TextureFormat::Bgra8UnormSrgb)
        );
        assert_eq!(
            negotiate_surface_format(
                &caps(
                    vec![TextureFormat::Bgra8Unorm, TextureFormat::Rgba16Float],
                    vec![]
                ),
                &default
            ),
            sdr(TextureFormat::Bgra8Unorm)
        );
        assert_eq!(
            negotiate_surface_format(
                &caps(
                    vec![TextureFormat::Rgba8UnormSrgb, TextureFormat::Bgra8UnormSrgb],
                    vec![]
                ),
                &default
            ),
            sdr(TextureFormat::Rgba8UnormSrgb)
        );
    }

    #[test]
    fn hdr_takes_the_first_supported_color_space_in_preference_order() {
        assert_eq!(
            negotiate_hdr(&metal_like()),
            pq(TextureFormat::Rgb10a2Unorm)
        );
        assert_eq!(
            negotiate_hdr(&vulkan_hdr_like()),
            pq(TextureFormat::Rgb10a2Unorm)
        );
        assert_eq!(negotiate_hdr(&scrgb_only()), SCRGB_LINEAR);
        assert_eq!(negotiate_hdr(&web_like()), EXTENDED_SRGB);
        assert_eq!(negotiate_hdr(&extended_p3_only()), EXTENDED_P3);
    }

    /// A driver in OS HDR mode that lists formats only in explicit color
    /// spaces.
    fn pq_only() -> wgpu::SurfaceCapabilities {
        caps(
            vec![],
            vec![fc(TextureFormat::Rgb10a2Unorm, Flags::BT2100_PQ)],
        )
    }

    #[test]
    fn empty_auto_formats_fall_back_to_an_explicit_color_space_for_hdr_requests() {
        assert_eq!(negotiate_hdr(&pq_only()), pq(TextureFormat::Rgb10a2Unorm));
        assert_eq!(
            negotiate_override(&pq_only(), SurfaceColorSpace::ScRgbLinear),
            pq(TextureFormat::Rgb10a2Unorm)
        );

        let extended_p3_only = caps(
            vec![],
            vec![fc(TextureFormat::Rgba16Float, Flags::EXTENDED_DISPLAY_P3)],
        );
        assert_eq!(negotiate_hdr(&extended_p3_only), EXTENDED_P3);
    }

    #[test]
    fn a_lost_color_space_renegotiates_to_the_next_best() {
        let pq_surface = pq(TextureFormat::Rgb10a2Unorm);

        // The OS HDR setting is turned off: HDR10 is gone, and `hdr` falls
        // back to SDR.
        assert!(color_space_lost(
            &sdr_only(),
            pq_surface.format,
            pq_surface.color_space
        ));
        assert_eq!(
            negotiate_hdr(&sdr_only()),
            sdr(TextureFormat::Bgra8UnormSrgb)
        );

        // HDR10 is gone but scRGB remains: `hdr` moves to the next best.
        assert!(color_space_lost(
            &scrgb_only(),
            pq_surface.format,
            pq_surface.color_space
        ));
        assert_eq!(negotiate_hdr(&scrgb_only()), SCRGB_LINEAR);

        // An override does not move to another HDR color space.
        assert_eq!(
            negotiate_override(&scrgb_only(), SurfaceColorSpace::Pq),
            sdr(TextureFormat::Bgra8UnormSrgb)
        );
    }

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

    #[test]
    fn a_color_space_change_waits_for_surface_configuration() {
        let (mut render_world, render_window) = worlds_with_primary_window();
        let mut schedule = Schedule::default();
        schedule.add_systems(extract_windows);
        schedule.run(&mut render_world);

        let mut main_world = render_world.resource_mut::<MainWorld>();
        let mut windows = main_world.query_filtered::<Entity, With<Window>>();
        let entity = windows.single(&main_world).unwrap();
        main_world.entity_mut(entity).insert(DisplayTarget {
            hdr: true,
            ..default()
        });
        schedule.run(&mut render_world);
        schedule.run(&mut render_world);

        let window = render_world.get::<ExtractedWindow>(render_window).unwrap();
        assert!(window.color_space_request_changed);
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
        /// The number of old output views still alive at each configuration.
        configurations: Arc<Mutex<Vec<usize>>>,
    }

    impl ConfiguredWindow {
        /// The noop backend has no surface capabilities, so it rejects each configuration with an
        /// error, which is where configurations are recorded.
        fn new() -> Self {
            let (instance, adapter, device, _) = create_dummy_renderer();
            let configurations = Arc::new(Mutex::new(Vec::new()));
            let recorded = configurations.clone();
            let output = texture(&device).default_view;
            let old_output = texture(&device).default_view;
            let outputs =
                [&output, &old_output].map(|view| Arc::downgrade(&view.as_core().unwrap()));
            device.wgpu_device().on_uncaptured_error(Arc::new(move |_| {
                let live = outputs
                    .iter()
                    .filter(|view| view.strong_count() != 0)
                    .count();
                recorded.lock().unwrap().push(live);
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
                        transparent: false,
                        display_target: default(),
                        color_space_request_changed: false,
                        resolved_color_space: Some(SurfaceColorSpace::Srgb),
                        needs_initial_present: false,
                    },
                    handle.clone(),
                    SurfaceData {
                        surface: Some(wrap_surface(surface, &handle)),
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
                        supported_color_spaces: SurfaceColorSpaces::EMPTY,
                        resolved_color_space: SurfaceColorSpace::Srgb,
                        acquire_deferred: false,
                        acquisition_stub: None,
                        capabilities_stub: Some(|| {
                            caps(vec![FORMAT], vec![fc(FORMAT, Flags::SRGB)])
                        }),
                    },
                ))
                .id();
            let current_camera = world.spawn(camera(&device, main_window, output)).id();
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
                texture_binding_view_dimension: None,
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
                tonemap_in_shader: false,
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

    #[test]
    fn frame_latency_defaults_to_two_and_honors_explicit_depths() {
        let mut test = ConfiguredWindow::new();
        let mut window = test.extracted_window();
        for mode in [
            PresentMode::Immediate,
            PresentMode::Mailbox,
            PresentMode::Fifo,
            PresentMode::AutoNoVsync,
        ] {
            window.present_mode = mode;
            window.desired_maximum_frame_latency = None;
            assert_eq!(window.requested_frame_latency(), 2);
            for depth in [1, 3] {
                window.desired_maximum_frame_latency = frame_latency(depth);
                assert_eq!(window.requested_frame_latency(), depth);
            }
        }
    }

    /// A queue depth change reconfigures the same surface once and keeps the main textures, after
    /// releasing every view of the old swap chain, which DXGI requires.
    #[test]
    fn a_frame_latency_change_reconfigures_the_surface_in_place() {
        let mut test = ConfiguredWindow::new();
        let added = surface_added(&test.world, test.window);
        let main_textures = test.main_textures();
        assert!(test.has_output(test.camera) && test.has_output(test.retained_camera));
        assert!(!test.needs_configuration());

        test.extracted_window().desired_maximum_frame_latency = frame_latency(1);
        assert!(test.needs_configuration());
        test.configure_surfaces();

        assert_eq!(*test.configurations.lock().unwrap(), [0]);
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

    #[test]
    fn a_latency_change_renegotiates_when_the_display_loses_hdr() {
        let mut test = ConfiguredWindow::new();
        let hdr = vulkan_hdr_like();
        let mut surface = test.world.get_mut::<SurfaceData>(test.window).unwrap();
        surface.apply_negotiated(negotiate_hdr(&hdr));
        surface.supported_color_spaces = supported_color_spaces(&hdr);
        surface.capabilities_stub = Some(sdr_only);
        let mut window = test.extracted_window();
        window.display_target.hdr = true;
        window.resolved_color_space = Some(SurfaceColorSpace::Pq);
        assert!(!test.needs_configuration());

        test.extracted_window().desired_maximum_frame_latency = frame_latency(1);
        test.configure_surfaces();

        let surface = test.world.get::<SurfaceData>(test.window).unwrap();
        assert_eq!(surface.configuration.desired_maximum_frame_latency, 1);
        assert_eq!(
            surface.configuration.color_space,
            wgpu::SurfaceColorSpace::Auto
        );
        assert_eq!(surface.configuration.format, TextureFormat::Bgra8UnormSrgb);
        assert_eq!(
            surface.supported_color_spaces,
            supported_color_spaces(&sdr_only())
        );
        assert_eq!(
            test.extracted_window().resolved_color_space,
            Some(SurfaceColorSpace::Srgb)
        );
        assert_eq!(*test.configurations.lock().unwrap(), [0]);
        assert!(!test.needs_configuration());
    }

    #[test]
    fn failed_capability_discovery_suspends_acquisition_until_recovery() {
        for failure in [CurrentSurfaceTexture::Outdated, CurrentSurfaceTexture::Lost] {
            let mut test =
                ConfiguredWindow::with_two_prepared_cameras(|| CurrentSurfaceTexture::Occluded);
            test.world.init_resource::<DeferSwapChainAcquisition>();
            let mut surface = test.world.get_mut::<SurfaceData>(test.window).unwrap();
            surface.recovery.observe(&failure);
            // The noop surface returns empty capabilities.
            surface.capabilities_stub = None;
            let seen = test.render_frame();
            assert_eq!(seen.acquisitions, [0; 3]);
            assert!(seen.rendered.is_empty());
            assert!(test.configurations.lock().unwrap().is_empty());
            assert!(test.needs_configuration());

            let mut surface = test.world.get_mut::<SurfaceData>(test.window).unwrap();
            assert!(surface.recovery.needs_recreation());
            surface.capabilities_stub = Some(sdr_only);
            assert_eq!(test.render_frame().acquisitions, [0, 0, 1]);
            assert_eq!(test.configurations.lock().unwrap().len(), 1);
            assert!(!test.needs_configuration());
        }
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
        test.world
            .init_resource::<crate::view::ManualDisplayTargets>();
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

    /// An HDR surface may use an 8-bit format without an sRGB view.
    #[test]
    fn deferred_output_uses_the_negotiated_view_format() {
        let mut test =
            ConfiguredWindow::with_two_prepared_cameras(|| CurrentSurfaceTexture::Occluded);
        test.world.init_resource::<DeferSwapChainAcquisition>();
        for target in [
            pq(TextureFormat::Rgba8Unorm),
            sdr(TextureFormat::Rgba8Unorm),
        ] {
            test.world
                .get_mut::<SurfaceData>(test.window)
                .unwrap()
                .apply_negotiated(target);
            let expected = target.texture_view_format().unwrap_or(target.format);
            let seen = test.render_frame();
            assert_eq!(
                seen.prepared,
                [(Some(UVec2::splat(4)), Some(expected), false); 2]
            );
            assert_eq!(
                test.extracted_window().swap_chain_texture_view_format,
                Some(expected)
            );
        }
    }

    #[test]
    fn direct_acquisition_clears_stale_views_and_records_surface_loss() {
        let mut test = ConfiguredWindow::new();
        let device = test.world.resource::<RenderDevice>().clone();
        let mut query = test
            .world
            .query::<(&mut ExtractedWindow, &mut SurfaceData)>();
        let (mut window, mut surface) = query.get_mut(&mut test.world, test.window).unwrap();
        surface.acquisition_stub = Some(AcquisitionStub {
            count: default(),
            result: || CurrentSurfaceTexture::Lost,
        });
        assert!(window.swap_chain_texture_view.is_some());
        assert!(surface
            .try_acquire_direct_swapchain(&mut window, &device)
            .is_none());
        assert!(window.swap_chain_texture_view.is_none());
        assert!(surface.needs_reconfiguration());
    }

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

    /// A presented view cannot keep cameras rendering after a failed early or late acquisition.
    #[test]
    fn a_failed_acquisition_drops_a_stale_view() {
        for deferred in [false, true] {
            let mut test =
                ConfiguredWindow::with_two_prepared_cameras(|| CurrentSurfaceTexture::Occluded);
            if deferred {
                test.world.init_resource::<DeferSwapChainAcquisition>();
            }
            let stale = texture(test.world.resource::<RenderDevice>()).default_view;
            let mut window = test.extracted_window();
            window.swap_chain_texture_view = Some(stale);
            assert!(window.swap_chain_texture.is_none());

            let seen = test.render_frame();
            assert!(test.extracted_window().swap_chain_texture_view.is_none());
            assert!(seen.rendered.is_empty());
            assert!(!test.world.entity(test.camera).contains::<ViewTarget>());
            if deferred {
                assert_eq!(seen.prepared, [DEFERRED_OUTPUT; 2]);
                assert_eq!(seen.acquisitions, [0, 0, 1]);
            } else {
                assert!(seen.prepared.is_empty());
                assert_eq!(seen.acquisitions, [1, 1, 1]);
            }
        }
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
