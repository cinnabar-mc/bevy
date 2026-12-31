#[cfg(not(target_family = "wasm"))]
use crate::pipelined_rendering::FastRenderFrame;
use crate::{
    gpu_readback,
    render_asset::RenderAssets,
    render_resource::{
        BindGroup, BindGroupEntries, Buffer, BufferUsages, PipelineCache,
        SpecializedRenderPipeline, SpecializedRenderPipelines, Texture, TextureUsages, TextureView,
    },
    renderer::RenderDevice,
    sync_world::MainEntity,
    texture::{GpuImage, ManualTextureViews, OutputColorAttachment},
    view::{
        prepare_view_attachments, prepare_view_targets, ExtractedWindow, SurfaceData,
        ViewTargetAttachments,
    },
    ExtractSchedule, GpuResourceAppExt, MainWorld, Render, RenderApp, RenderStartup, RenderSystems,
};
use alloc::{borrow::Cow, collections::VecDeque, sync::Arc};
use bevy_app::{First, Plugin, Update};
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer, Handle, RenderAssetUsages};
use bevy_camera::{ManualTextureViewHandle, NormalizedRenderTarget, RenderTarget};
use bevy_color::{ColorToPacked, LinearRgba, Srgba};
use bevy_derive::{Deref, DerefMut};
use bevy_diagnostic::FrameCount;
use bevy_ecs::{
    component::ComponentIdFor, entity::EntityHashMap, message::message_update_system, prelude::*,
    system::SystemState,
};
use bevy_image::{Image, TextureFormatPixelInfo, ToExtents};
use bevy_log::{error, info, warn};
use bevy_material::{
    bind_group_layout_entries::{binding_types::texture_2d, BindGroupLayoutEntries},
    descriptor::{
        BindGroupLayoutDescriptor, CachedRenderPipelineId, FragmentState, RenderPipelineDescriptor,
        VertexState,
    },
};
use bevy_platform::collections::HashSet;
use bevy_reflect::Reflect;
use bevy_shader::Shader;
use bevy_tasks::AsyncComputeTaskPool;
use bevy_utils::default;
use bevy_window::{PrimaryWindow, WindowRef};
use core::ops::Deref;
use std::{
    path::Path,
    sync::{
        mpsc::{Receiver, Sender},
        Mutex,
    },
};
use wgpu::{CommandEncoder, Extent3d, TextureFormat};

#[derive(EntityEvent, Reflect, Deref, DerefMut, Debug)]
#[reflect(Debug, Event)]
pub struct ScreenshotCaptured {
    pub entity: Entity,
    /// The [`FrameCount`] main-world systems saw on the frame the image shows; a deferred
    /// request names the later frame that captured it.
    pub frame_count: u32,
    #[deref]
    pub image: Image,
}

/// A component that signals to the renderer to capture a screenshot this frame.
///
/// This component should be spawned on a new entity with an observer that will trigger
/// with [`ScreenshotCaptured`] when the screenshot is ready.
///
/// Screenshots are captured asynchronously and may not be available immediately after the frame
/// that the component is spawned on. The observer should be used to handle the screenshot when it
/// is ready.
///
/// Note that the screenshot entity will be despawned after the screenshot is captured and the
/// observer is triggered.
///
/// # Usage
///
/// ```
/// # use bevy_ecs::prelude::*;
/// # use bevy_render::view::screenshot::{save_to_disk, Screenshot};
///
/// fn take_screenshot(mut commands: Commands) {
///    commands.spawn(Screenshot::primary_window())
///       .observe(save_to_disk("screenshot.png"));
/// }
/// ```
#[derive(Component, Deref, DerefMut, Reflect, Debug)]
#[reflect(Component, Debug)]
pub struct Screenshot(pub RenderTarget);

/// A marker component that indicates that a screenshot is currently being captured.
#[derive(Component, Default)]
pub struct Capturing;

/// A marker component that indicates that a screenshot has been captured, the image is ready, and
/// the screenshot entity can be despawned.
#[derive(Component, Default)]
pub struct Captured;

impl Screenshot {
    /// Capture a screenshot of the provided window entity.
    pub fn window(window: Entity) -> Self {
        Self(RenderTarget::Window(WindowRef::Entity(window)))
    }

    /// Capture a screenshot of the primary window, if one exists.
    pub fn primary_window() -> Self {
        Self(RenderTarget::Window(WindowRef::Primary))
    }

    /// Capture a screenshot of the provided render target image.
    pub fn image(image: Handle<Image>) -> Self {
        Self(RenderTarget::Image(image.into()))
    }

    /// Capture a screenshot of the provided manual texture view.
    pub fn texture_view(texture_view: ManualTextureViewHandle) -> Self {
        Self(RenderTarget::TextureView(texture_view))
    }
}

struct ScreenshotPreparedState {
    pub texture: Texture,
    pub buffer: Buffer,
    pub bind_group: BindGroup,
    pub pipeline_id: CachedRenderPipelineId,
    pub size: Extent3d,
}

#[derive(Resource, Deref, DerefMut)]
pub struct CapturedScreenshots(pub Arc<Mutex<Receiver<ScreenshotCaptured>>>);

/// The render targets captured this frame, by the main-world entity of their [`Screenshot`].
#[derive(Resource, Deref, DerefMut, Default)]
pub struct RenderScreenshotTargets(EntityHashMap<NormalizedRenderTarget>);

impl RenderScreenshotTargets {
    /// Whether a screenshot of `window`, a main-world entity, is captured this frame.
    pub fn captures_window(&self, window: Entity) -> bool {
        self.values().any(
            |target| matches!(target, NormalizedRenderTarget::Window(w) if w.entity() == window),
        )
    }
}

#[derive(Resource, Deref, DerefMut, Default)]
struct RenderScreenshotsPrepared {
    #[deref]
    states: EntityHashMap<ScreenshotPreparedState>,
    pending: VecDeque<(Entity, NormalizedRenderTarget)>,
}

/// Release the previous frame's captures while preserving requests awaiting recovery.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn reset_replay_screenshots(world: &mut World) {
    if let Some(mut targets) = world.get_resource_mut::<RenderScreenshotTargets>() {
        targets.clear();
    }
    if let Some(mut prepared) = world.get_resource_mut::<RenderScreenshotsPrepared>() {
        prepared.clear();
    }
}

#[derive(Resource, Deref, DerefMut)]
struct RenderScreenshotsSender(Sender<ScreenshotCaptured>);

/// Saves the captured screenshot to disk at the provided path.
///
/// A screenshot of an 8-bit render target saves to any format `image`
/// supports. A screenshot of an `Rgba16Float` or `Rgba32Float` render target,
/// for example an `Hdr` camera rendering to an `Image`, holds values outside
/// `0..=1`. Those are kept in `.exr` and `.hdr`. Any other format clips to
/// `0..=1` and converts to 8-bit sRGB, with a warning. `.exr` needs the `exr`
/// cargo feature.
pub fn save_to_disk(path: impl AsRef<Path>) -> impl FnMut(On<ScreenshotCaptured>) {
    let path = path.as_ref().to_owned();
    move |screenshot_captured| {
        use image::{DynamicImage, ImageFormat};

        let img = screenshot_captured.image.clone();
        match img.try_into_dynamic() {
            Ok(dyn_img) => match ImageFormat::from_path(&path) {
                Ok(format) => {
                    let is_float = matches!(
                        dyn_img,
                        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)
                    );
                    let img = if is_float {
                        match format {
                            ImageFormat::OpenExr => dyn_img,
                            ImageFormat::Hdr => {
                                let mut rgb = dyn_img.into_rgb32f();
                                // `image`'s Radiance encoder stores one shared exponent byte per
                                // pixel, computed as `floor(log2(max)) + 1` in `i32` and stored as
                                // `(exp + 128) as u8`, with no range checks. An infinite channel
                                // overflows the `i32` add, and a channel at or above 2^127 or below
                                // 2^-128 wraps the exponent byte. Clamp to `0.0..=2^126`, and
                                // replace NaN and values below `f32::MIN_POSITIVE` with zero, so
                                // the encoder accepts every value.
                                let max = bevy_math::ops::exp2(126.0);
                                for value in rgb.iter_mut() {
                                    *value = value.clamp(0.0, max);
                                    if !value.is_normal() {
                                        *value = 0.0;
                                    }
                                }
                                DynamicImage::ImageRgb32F(rgb)
                            }
                            _ => {
                                warn!(
                                    "Saving a floating point screenshot as 8-bit RGB. \
                                    Values above 1.0 are clipped. \
                                    Save to an .exr or .hdr path to keep them."
                                );
                                let rgb = dyn_img.into_rgb32f();
                                let encoded =
                                    image::RgbImage::from_fn(rgb.width(), rgb.height(), |x, y| {
                                        let [r, g, b] = rgb.get_pixel(x, y).0;
                                        image::Rgb(
                                            Srgba::from(LinearRgba::rgb(r, g, b))
                                                .to_u8_array_no_alpha(),
                                        )
                                    });
                                DynamicImage::ImageRgb8(encoded)
                            }
                        }
                    } else {
                        // discard the alpha channel which stores brightness values when HDR is enabled to make sure
                        // the screenshot looks right
                        DynamicImage::ImageRgb8(dyn_img.to_rgb8())
                    };
                    #[cfg(not(target_family = "wasm"))]
                    match img.save_with_format(&path, format) {
                        Ok(_) => info!("Screenshot saved to {}", path.display()),
                        Err(e) => error!("Cannot save screenshot, IO error: {e}"),
                    }

                    #[cfg(target_family = "wasm")]
                    {
                        let save_screenshot = || {
                            use image::EncodableLayout;
                            use wasm_bindgen::{JsCast, JsValue};

                            let mut image_buffer = std::io::Cursor::new(Vec::new());
                            img.write_to(&mut image_buffer, format)
                                .map_err(|e| JsValue::from_str(&format!("{e}")))?;

                            let parts = js_sys::Array::of1(
                                &js_sys::Uint8Array::new_from_slice(
                                    image_buffer.into_inner().as_bytes(),
                                )
                                .into(),
                            );
                            let blob = web_sys::Blob::new_with_u8_array_sequence(&parts)?;
                            let url = web_sys::Url::create_object_url_with_blob(&blob)?;
                            let window = web_sys::window().unwrap();
                            let document = window.document().unwrap();
                            let link = document.create_element("a")?;
                            link.set_attribute("href", &url)?;
                            link.set_attribute(
                                "download",
                                path.file_name()
                                    .and_then(|filename| filename.to_str())
                                    .ok_or_else(|| JsValue::from_str("Invalid filename"))?,
                            )?;
                            let html_element = link.dyn_into::<web_sys::HtmlElement>()?;
                            html_element.click();
                            web_sys::Url::revoke_object_url(&url)?;
                            Ok::<(), JsValue>(())
                        };

                        match (save_screenshot)() {
                            Ok(_) => info!("Screenshot saved to {}", path.display()),
                            Err(e) => error!("Cannot save screenshot, error: {e:?}"),
                        };
                    }
                }
                Err(e) => error!("Cannot save screenshot, requested format not recognized: {e}"),
            },
            Err(e) => error!("Cannot save screenshot, screen format cannot be understood: {e}"),
        }
    }
}

/// Despawns last frame's captured screenshots. The despawn checks for captured entities when it
/// applies, after every command queued ahead of it in the same flush, so a [`Captured`] queued
/// earlier in that flush is despawned too. With none present it skips the despawn, which builds
/// a query each time. Captured entities hidden by any disabling component count too, so a queued
/// re-enable still has them despawned.
fn clear_screenshots(mut commands: Commands, captured: ComponentIdFor<Captured>) {
    let captured = captured.get();
    commands.queue(move |world: &mut World| {
        // The component index lists every archetype holding `Captured`, whatever default query
        // filters would hide.
        let archetypes = world.archetypes();
        let any_captured = archetypes
            .component_index()
            .get(&captured)
            .is_some_and(|holding| {
                holding
                    .keys()
                    .any(|&archetype| !archetypes[archetype].is_empty())
            });
        if any_captured {
            world.despawn_all::<With<Captured>>();
        }
    });
}

pub fn trigger_screenshots(
    mut commands: Commands,
    captured_screenshots: ResMut<CapturedScreenshots>,
) {
    let captured_screenshots = captured_screenshots.lock().unwrap();
    while let Ok(captured) = captured_screenshots.try_recv() {
        commands.queue(move |world: &mut World| {
            let Ok(mut entity) = world.get_entity_mut(captured.entity) else {
                return;
            };
            if entity.contains::<Screenshot>() && !entity.contains::<Captured>() {
                entity.insert(Captured);
                world.trigger(captured);
            }
        });
    }
}

fn extract_screenshots(
    mut targets: ResMut<RenderScreenshotTargets>,
    mut prepared: ResMut<RenderScreenshotsPrepared>,
    mut main_world: ResMut<MainWorld>,
    mut system_state: Local<
        Option<
            SystemState<(
                Commands,
                Query<Entity, With<PrimaryWindow>>,
                Query<(Entity, &Screenshot), Without<Capturing>>,
            )>,
        >,
    >,
    mut seen_targets: Local<HashSet<NormalizedRenderTarget>>,
) {
    let pending = &mut prepared.pending;
    pending.retain(|(entity, _)| main_world.get::<Screenshot>(*entity).is_some());
    if system_state.is_none() {
        *system_state = Some(SystemState::new(&mut main_world));
    }
    let system_state = system_state.as_mut().unwrap();
    let (mut commands, primary_window, screenshots) =
        system_state.get_mut(&mut main_world).unwrap();

    targets.clear();
    seen_targets.clear();

    let primary_window = primary_window.iter().next();

    for (entity, screenshot) in screenshots.iter() {
        let render_target = screenshot.0.clone();
        let Some(render_target) = render_target.normalize(primary_window) else {
            warn!(
                "Unknown render target for screenshot, skipping: {:?}",
                render_target
            );
            continue;
        };
        pending.push_back((entity, render_target));
        commands.entity(entity).insert(Capturing);
    }

    // Serve one request per target in arrival order, independent of ECS table row changes.
    for (entity, target) in pending.iter() {
        if seen_targets.insert(target.clone()) {
            targets.insert(*entity, target.clone());
        }
    }

    system_state.apply(&mut main_world);
}

fn prepare_screenshots(
    #[cfg(not(target_family = "wasm"))] fast: Option<Res<FastRenderFrame>>,
    targets: Res<RenderScreenshotTargets>,
    mut prepared: ResMut<RenderScreenshotsPrepared>,
    window_surfaces: Query<(MainEntity, &ExtractedWindow, &SurfaceData)>,
    render_device: Res<RenderDevice>,
    screenshot_pipeline: Res<ScreenshotToScreenPipeline>,
    pipeline_cache: Res<PipelineCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<ScreenshotToScreenPipeline>>,
    images: Res<RenderAssets<GpuImage>>,
    manual_texture_views: Res<ManualTextureViews>,
    mut view_target_attachments: ResMut<ViewTargetAttachments>,
) {
    prepared.clear();
    #[cfg(not(target_family = "wasm"))]
    if fast.is_some_and(|frame| frame.0) {
        return;
    }
    for (entity, target) in targets.iter() {
        match target {
            NormalizedRenderTarget::Window(window) => {
                let window = window.entity();
                let Some((_, extracted, surface_data)) =
                    window_surfaces.iter().find(|(e, _, _)| *e == window)
                else {
                    warn!("Unknown window for screenshot, skipping: {}", window);
                    continue;
                };
                if !extracted.is_drawable(render_device.limits().max_texture_dimension_2d)
                    || extracted.swap_chain_texture.is_none()
                {
                    continue;
                }
                let view_format = surface_data.output_format();
                let size = Extent3d {
                    width: surface_data.configuration.width,
                    height: surface_data.configuration.height,
                    ..default()
                };
                let (texture_view, state) = prepare_screenshot_state(
                    size,
                    view_format,
                    &render_device,
                    &screenshot_pipeline,
                    &pipeline_cache,
                    &mut pipelines,
                );
                prepared.insert(*entity, state);
                view_target_attachments.insert(
                    target.clone(),
                    OutputColorAttachment::new(texture_view.clone(), view_format),
                );
            }
            NormalizedRenderTarget::Image(image) => {
                let Some(gpu_image) = images.get(&image.handle) else {
                    warn!("Unknown image for screenshot, skipping: {:?}", image);
                    continue;
                };
                let view_format = gpu_image.view_format();
                let (texture_view, state) = prepare_screenshot_state(
                    gpu_image.texture_descriptor.size,
                    view_format,
                    &render_device,
                    &screenshot_pipeline,
                    &pipeline_cache,
                    &mut pipelines,
                );
                prepared.insert(*entity, state);
                view_target_attachments.insert(
                    target.clone(),
                    OutputColorAttachment::new(texture_view.clone(), view_format),
                );
            }
            NormalizedRenderTarget::TextureView(texture_view) => {
                let Some(manual_texture_view) = manual_texture_views.get(texture_view) else {
                    warn!(
                        "Unknown manual texture view for screenshot, skipping: {:?}",
                        texture_view
                    );
                    continue;
                };
                let view_format = manual_texture_view.view_format;
                let size = manual_texture_view.size.to_extents();
                let (texture_view, state) = prepare_screenshot_state(
                    size,
                    view_format,
                    &render_device,
                    &screenshot_pipeline,
                    &pipeline_cache,
                    &mut pipelines,
                );
                prepared.insert(*entity, state);
                view_target_attachments.insert(
                    target.clone(),
                    OutputColorAttachment::new(texture_view.clone(), view_format),
                );
            }
            NormalizedRenderTarget::None { .. } => {
                // Nothing to screenshot!
            }
        }
    }

    // Retire successful requests before a replay can discard their GPU state.
    let RenderScreenshotsPrepared { states, pending } = &mut *prepared;
    pending.retain(|(entity, _)| !states.contains_key(entity));
}

fn prepare_screenshot_state(
    size: Extent3d,
    format: TextureFormat,
    render_device: &RenderDevice,
    pipeline: &ScreenshotToScreenPipeline,
    pipeline_cache: &PipelineCache,
    pipelines: &mut SpecializedRenderPipelines<ScreenshotToScreenPipeline>,
) -> (TextureView, ScreenshotPreparedState) {
    let texture = render_device.create_texture(&wgpu::TextureDescriptor {
        label: Some("screenshot-capture-rendertarget"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::COPY_SRC
            | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let texture_view = texture.create_view(&Default::default());
    let buffer = render_device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screenshot-transfer-buffer"),
        size: gpu_readback::get_aligned_size(size, format.pixel_size().unwrap_or(0) as u32) as u64,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = render_device.create_bind_group(
        "screenshot-to-screen-bind-group",
        &pipeline_cache.get_bind_group_layout(&pipeline.bind_group_layout),
        &BindGroupEntries::single(&texture_view),
    );
    let pipeline_id = pipelines.specialize(pipeline_cache, pipeline, format);

    (
        texture_view,
        ScreenshotPreparedState {
            texture,
            buffer,
            bind_group,
            pipeline_id,
            size,
        },
    )
}

pub struct ScreenshotPlugin;

impl Plugin for ScreenshotPlugin {
    fn build(&self, app: &mut bevy_app::App) {
        embedded_asset!(app, "screenshot.wesl");

        let (tx, rx) = std::sync::mpsc::channel();
        app.register_type::<Screenshot>()
            .register_type::<ScreenshotCaptured>()
            .insert_resource(CapturedScreenshots(Arc::new(Mutex::new(rx))))
            .add_systems(
                First,
                clear_screenshots
                    .after(message_update_system)
                    .before(ApplyDeferred),
            )
            .add_systems(Update, trigger_screenshots);

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app
            .insert_resource(RenderScreenshotsSender(tx))
            .init_resource::<RenderScreenshotTargets>()
            .init_resource::<RenderScreenshotsPrepared>()
            .init_gpu_resource::<SpecializedRenderPipelines<ScreenshotToScreenPipeline>>()
            .add_systems(RenderStartup, init_screenshot_to_screen_pipeline)
            .add_systems(ExtractSchedule, extract_screenshots.ambiguous_with_all())
            .add_systems(
                Render,
                prepare_screenshots
                    .after(prepare_view_attachments)
                    .before(prepare_view_targets)
                    .in_set(RenderSystems::PrepareViews),
            );
    }
}

#[derive(Resource)]
pub struct ScreenshotToScreenPipeline {
    pub bind_group_layout: BindGroupLayoutDescriptor,
    pub shader: Handle<Shader>,
}

pub fn init_screenshot_to_screen_pipeline(mut commands: Commands, asset_server: Res<AssetServer>) {
    let bind_group_layout = BindGroupLayoutDescriptor::new(
        "screenshot-to-screen-bgl",
        &BindGroupLayoutEntries::single(
            wgpu::ShaderStages::FRAGMENT,
            texture_2d(wgpu::TextureSampleType::Float { filterable: false }),
        ),
    );

    let shader = load_embedded_asset!(asset_server.as_ref(), "screenshot.wesl");

    commands.insert_resource(ScreenshotToScreenPipeline {
        bind_group_layout,
        shader,
    });
}

impl SpecializedRenderPipeline for ScreenshotToScreenPipeline {
    type Key = TextureFormat;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        RenderPipelineDescriptor {
            label: Some(Cow::Borrowed("screenshot-to-screen")),
            layout: vec![self.bind_group_layout.clone()],
            vertex: VertexState {
                shader: self.shader.clone(),
                ..default()
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            multisample: Default::default(),
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                targets: vec![Some(wgpu::ColorTargetState {
                    format: key,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                ..default()
            }),
            ..default()
        }
    }
}

pub(crate) type SubmitScreenshotCommandsState<'w, 's> =
    Query<'w, 's, (MainEntity, &'s ExtractedWindow)>;

/// Returns whether any screenshot was prepared this frame and needs commands encoded; never in a
/// render world without screenshot support.
pub(crate) fn has_screenshot_commands(world: &World) -> bool {
    world
        .get_resource::<RenderScreenshotsPrepared>()
        .is_some_and(|prepared| !prepared.is_empty())
}

pub(crate) fn submit_screenshot_commands(
    world: &World,
    state: &mut SystemState<SubmitScreenshotCommandsState>,
    encoder: &mut CommandEncoder,
) {
    let targets = world.resource::<RenderScreenshotTargets>();
    let prepared = world.resource::<RenderScreenshotsPrepared>();
    let pipelines = world.resource::<PipelineCache>();
    let gpu_images = world.resource::<RenderAssets<GpuImage>>();
    let manual_texture_views = world.resource::<ManualTextureViews>();

    let windows = state.get(world).unwrap();

    for (entity, render_target) in targets.iter() {
        match render_target {
            NormalizedRenderTarget::Window(window) => {
                let window = window.entity();
                let Some((_, window)) = windows.iter().find(|(e, _)| *e == window) else {
                    continue;
                };
                let width = window.physical_width;
                let height = window.physical_height;
                let Some(texture_format) = window.swap_chain_texture_view_format else {
                    continue;
                };
                let Some(swap_chain_texture_view) = window.swap_chain_texture_view.as_ref() else {
                    continue;
                };
                render_screenshot(
                    encoder,
                    prepared,
                    pipelines,
                    entity,
                    width,
                    height,
                    texture_format,
                    swap_chain_texture_view,
                );
            }
            NormalizedRenderTarget::Image(image) => {
                let Some(gpu_image) = gpu_images.get(&image.handle) else {
                    warn!("Unknown image for screenshot, skipping: {:?}", image);
                    continue;
                };
                let width = gpu_image.texture_descriptor.size.width;
                let height = gpu_image.texture_descriptor.size.height;
                let texture_format = gpu_image.texture_descriptor.format;
                let texture_view = gpu_image.texture_view.deref();
                render_screenshot(
                    encoder,
                    prepared,
                    pipelines,
                    entity,
                    width,
                    height,
                    texture_format,
                    texture_view,
                );
            }
            NormalizedRenderTarget::TextureView(texture_view) => {
                let Some(texture_view) = manual_texture_views.get(texture_view) else {
                    warn!(
                        "Unknown manual texture view for screenshot, skipping: {:?}",
                        texture_view
                    );
                    continue;
                };
                let width = texture_view.size.x;
                let height = texture_view.size.y;
                let texture_format = texture_view.view_format;
                let texture_view = texture_view.texture_view.deref();
                render_screenshot(
                    encoder,
                    prepared,
                    pipelines,
                    entity,
                    width,
                    height,
                    texture_format,
                    texture_view,
                );
            }
            NormalizedRenderTarget::None { .. } => {
                // Nothing to screenshot!
            }
        };
    }
}

fn render_screenshot(
    encoder: &mut CommandEncoder,
    prepared: &RenderScreenshotsPrepared,
    pipelines: &PipelineCache,
    entity: &Entity,
    width: u32,
    height: u32,
    texture_format: TextureFormat,
    texture_view: &wgpu::TextureView,
) {
    if let Some(prepared_state) = &prepared.get(entity) {
        let extent = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(
            prepared_state.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &prepared_state.buffer,
                layout: gpu_readback::layout_data(extent, texture_format),
            },
            extent,
        );

        if let Some(pipeline) = pipelines.get_render_pipeline(prepared_state.pipeline_id) {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("screenshot_to_screen_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: texture_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &prepared_state.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

pub(crate) fn collect_screenshots(world: &mut World) {
    #[cfg(feature = "trace")]
    let _span = bevy_log::info_span!("collect_screenshots").entered();

    let sender = world.resource::<RenderScreenshotsSender>().deref().clone();
    let prepared = world.resource::<RenderScreenshotsPrepared>();

    for (entity, prepared) in prepared.iter() {
        let entity = *entity;
        // Extraction copies the count after `update_frame_count` advanced it in `Last`.
        let frame_count = world.resource::<FrameCount>().0.wrapping_sub(1);
        let sender = sender.clone();
        let width = prepared.size.width;
        let height = prepared.size.height;
        let texture_format = prepared.texture.format();
        let Ok(pixel_size) = texture_format.pixel_size() else {
            continue;
        };
        let buffer = prepared.buffer.clone();

        let finish = async move {
            let (tx, rx) = async_channel::bounded(1);
            let buffer_slice = buffer.slice(..);
            // The polling for this map call is done every frame when the command queue is submitted.
            buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
                if let Err(err) = result {
                    panic!("{}", err.to_string());
                }
                tx.try_send(()).unwrap();
            });
            rx.recv().await.unwrap();
            let data = buffer_slice.get_mapped_range().unwrap();
            // we immediately move the data to CPU memory to avoid holding the mapped view for long
            let mut result = Vec::from(&*data);
            drop(data);

            if result.len() != ((width * height) as usize * pixel_size) {
                // Our buffer has been padded because we needed to align to a multiple of 256.
                // We remove this padding here
                let initial_row_bytes = width as usize * pixel_size;
                let buffered_row_bytes =
                    gpu_readback::align_byte_size(width * pixel_size as u32) as usize;

                let mut take_offset = buffered_row_bytes;
                let mut place_offset = initial_row_bytes;
                for _ in 1..height {
                    result.copy_within(take_offset..take_offset + buffered_row_bytes, place_offset);
                    take_offset += buffered_row_bytes;
                    place_offset += initial_row_bytes;
                }
                result.truncate(initial_row_bytes * height as usize);
            }

            if let Err(e) = sender.send(ScreenshotCaptured {
                entity,
                frame_count,
                image: Image::new(
                    Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    wgpu::TextureDimension::D2,
                    result,
                    texture_format,
                    RenderAssetUsages::MAIN_WORLD,
                ),
            }) {
                error!("Failed to send screenshot: {}", e);
            }
        };

        AsyncComputeTaskPool::get().spawn(finish).detach();
    }
}

#[cfg(test)]
mod recovery_tests {
    use super::*;
    use bevy_ecs::system::RunSystemOnce;

    #[test]
    fn a_new_screenshot_does_not_discard_a_request_waiting_for_recovery() {
        let mut main = MainWorld::default();
        let window = main.spawn_empty().id();
        let first = main.spawn(Screenshot::window(window)).id();
        let mut world = World::new();
        world.insert_resource(main);
        world.init_resource::<RenderScreenshotTargets>();
        world.init_resource::<RenderScreenshotsPrepared>();
        let mut extraction = Schedule::default();
        extraction.add_systems(extract_screenshots);
        extraction.run(&mut world);
        let second = world
            .resource_mut::<MainWorld>()
            .spawn(Screenshot::window(window))
            .id();
        extraction.run(&mut world);
        assert!(world
            .resource::<MainWorld>()
            .get::<Screenshot>(first)
            .is_some());
        assert!(world
            .resource::<MainWorld>()
            .get::<Screenshot>(second)
            .is_some());
        let submitted = *world
            .resource::<RenderScreenshotTargets>()
            .keys()
            .next()
            .unwrap();
        let waiting = if submitted == first { second } else { first };
        assert!(world
            .resource::<MainWorld>()
            .get::<Capturing>(waiting)
            .is_some());
        // Completion removes the submitted request; the other must remain eligible.
        world
            .resource_mut::<MainWorld>()
            .entity_mut(submitted)
            .despawn();
        extraction.run(&mut world);
        assert!(world
            .resource::<RenderScreenshotTargets>()
            .contains_key(&waiting));
    }

    #[test]
    fn older_screenshots_progress_while_new_requests_keep_arriving() {
        let mut main = MainWorld::default();
        let window = main.spawn_empty().id();
        let first = main.spawn(Screenshot::window(window)).id();
        let mut world = World::new();
        world.insert_resource(main);
        world.init_resource::<RenderScreenshotTargets>();
        world.init_resource::<RenderScreenshotsPrepared>();
        let mut extraction = Schedule::default();
        extraction.add_systems(extract_screenshots);
        extraction.run(&mut world);
        let second = world
            .resource_mut::<MainWorld>()
            .spawn(Screenshot::window(window))
            .id();
        extraction.run(&mut world);
        assert!(world
            .resource::<RenderScreenshotTargets>()
            .contains_key(&first));
        let mut expected = VecDeque::from([first, second]);
        for _ in 0..8 {
            let new = world
                .resource_mut::<MainWorld>()
                .spawn(Screenshot::window(window))
                .id();
            expected.push_back(new);
            extraction.run(&mut world);
            let selected = *world
                .resource::<RenderScreenshotTargets>()
                .keys()
                .next()
                .unwrap();
            assert_eq!(Some(selected), expected.pop_front());
            // Model completion removing its request while new requests keep arriving.
            world
                .resource_mut::<MainWorld>()
                .entity_mut(selected)
                .despawn();
        }
    }

    #[test]
    fn unprepared_screenshot_is_extracted_again_after_a_suspended_frame() {
        let mut main = MainWorld::default();
        let window = main.spawn_empty().id();
        let request = main.spawn(Screenshot::window(window)).id();
        let mut world = World::new();
        world.insert_resource(main);
        world.init_resource::<RenderScreenshotTargets>();
        world.init_resource::<RenderScreenshotsPrepared>();
        let mut extraction = Schedule::default();
        extraction.add_systems(extract_screenshots);
        for _ in 0..3 {
            extraction.run(&mut world);
            assert!(world
                .resource::<RenderScreenshotTargets>()
                .contains_key(&request));
            assert!(world
                .resource::<MainWorld>()
                .get::<Capturing>(request)
                .is_some());
        }
        world
            .resource_mut::<MainWorld>()
            .entity_mut(request)
            .despawn();
        world.run_system_once(extract_screenshots).unwrap();
        assert!(world.resource::<RenderScreenshotTargets>().is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::{entity_disabling::Disabled, schedule::Schedule};

    #[test]
    fn duplicate_capture_after_despawn_is_ignored() {
        let mut world = World::new();
        let (sender, receiver) = std::sync::mpsc::channel();
        world.insert_resource(CapturedScreenshots(Arc::new(Mutex::new(receiver))));
        let entity = world.spawn(Screenshot::primary_window()).id();
        let mut delivery = Schedule::default();
        delivery.add_systems(trigger_screenshots);
        let mut cleanup = Schedule::default();
        cleanup.add_systems(clear_screenshots);
        let capture = || ScreenshotCaptured {
            entity,
            frame_count: 0,
            image: Image::default(),
        };
        sender.send(capture()).unwrap();
        delivery.run(&mut world);
        assert!(world.get::<Captured>(entity).is_some());
        cleanup.run(&mut world);
        assert!(world.get_entity(entity).is_err());
        world.add_observer(|_: On<ScreenshotCaptured>| -> () { panic!("duplicate capture") });
        sender.send(capture()).unwrap();
        delivery.run(&mut world);
    }

    #[test]
    fn clearing_despawns_only_captured_screenshots() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(clear_screenshots);
        let kept = world.spawn_empty().id();
        schedule.run(&mut world);
        assert!(world.get_entity(kept).is_ok());

        let captured = world.spawn(Captured).id();
        schedule.run(&mut world);
        assert!(world.get_entity(captured).is_err());
        assert!(world.get_entity(kept).is_ok());

        // A disabled capture re-enabled ahead of the flush is despawned in the same frame.
        let disabled = world.spawn((Captured, Disabled)).id();
        let mut reenable = Schedule::default();
        reenable.add_systems(
            (
                move |mut commands: Commands| {
                    commands.entity(disabled).remove::<Disabled>();
                },
                clear_screenshots,
            )
                .chain_ignore_deferred(),
        );
        reenable.run(&mut world);
        assert!(world.get_entity(disabled).is_err());
    }

    /// A disabling component an app registers, beyond Bevy's own.
    #[derive(Component)]
    struct Hibernating;

    #[test]
    fn a_capture_hidden_by_an_app_disabling_component_is_despawned_once_reenabled() {
        let mut world = World::new();
        world.register_disabling_component::<Hibernating>();
        let hidden = world.spawn((Captured, Hibernating)).id();
        let mut reenable = Schedule::default();
        reenable.add_systems(
            (
                move |mut commands: Commands| {
                    commands.entity(hidden).remove::<Hibernating>();
                },
                clear_screenshots,
            )
                .chain_ignore_deferred(),
        );
        reenable.run(&mut world);
        assert!(world.get_entity(hidden).is_err());
    }

    /// A capture queued earlier in the same flush, while no captured entity exists yet, is
    /// despawned by that flush's cleanup instead of surviving a frame.
    #[test]
    fn a_capture_queued_earlier_in_the_same_flush_is_despawned() {
        let mut world = World::new();
        let screenshot = world.spawn_empty().id();
        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                move |mut commands: Commands| {
                    commands.entity(screenshot).insert(Captured);
                },
                clear_screenshots,
            )
                .chain_ignore_deferred(),
        );
        schedule.run(&mut world);
        assert!(world.get_entity(screenshot).is_err());
    }
}
