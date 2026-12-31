pub mod composition;
pub mod display_target;
pub mod visibility;
pub mod window;

use bevy_camera::{
    primitives::Frustum, Camera, CameraMainTextureUsages, ClearColor, ClearColorConfig,
    CompositingSpace, Exposure, MainPassResolutionOverride, NormalizedRenderTarget,
};
use bevy_diagnostic::FrameCount;
pub use composition::*;
pub use display_target::*;
pub use visibility::*;
pub use window::*;

use crate::{
    camera::{ExtractedCamera, MipBias, NormalizedRenderTargetExt as _, TemporalJitter},
    extract_component::ExtractComponentPlugin,
    extract_resource::ExtractResourcePlugin,
    occlusion_culling::OcclusionCulling,
    render_asset::RenderAssets,
    render_phase::ViewRangefinder3d,
    render_resource::{
        BindGroup, BufferId, DynamicUniformBuffer, ShaderType, Texture, TextureView, TextureViewId,
    },
    renderer::{RenderAdapter, RenderDevice, RenderQueue},
    sync_world::MainEntity,
    texture::{
        CachedTexture, ColorAttachment, DepthStencilAttachment, GpuImage, ManualTextureViews,
        OutputColorAttachment, TextureCache,
    },
    GpuResourceAppExt, Render, RenderApp, RenderSystems,
};
use alloc::sync::{Arc, Weak};
use bevy_app::{App, Plugin};
use bevy_color::{LinearRgba, Oklaba, Srgba};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{entity_disabling::DefaultQueryFilters, prelude::*};
use bevy_extract_macros::ExtractComponent;
use bevy_image::ToExtents;
use bevy_math::{mat3, vec2, vec3, Mat3, Mat4, UVec2, UVec4, Vec2, Vec3, Vec4, Vec4Swizzles};
use bevy_platform::collections::{hash_map::Entry, HashMap};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_transform::components::GlobalTransform;
use core::{
    ops::Range,
    sync::atomic::{AtomicUsize, Ordering},
};
use wgpu::{
    BufferUsages, Color as WgpuColor, DownlevelFlags, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, StoreOp, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages,
};

/// The matrix that converts from the RGB to the LMS color space.
///
/// To derive this, first we convert from RGB to [CIE 1931 XYZ]:
///
/// ```text
/// ⎡ X ⎤   ⎡ 0.490  0.310  0.200 ⎤ ⎡ R ⎤
/// ⎢ Y ⎥ = ⎢ 0.177  0.812  0.011 ⎥ ⎢ G ⎥
/// ⎣ Z ⎦   ⎣ 0.000  0.010  0.990 ⎦ ⎣ B ⎦
/// ```
///
/// Then we convert to LMS according to the [CAM16 standard matrix]:
///
/// ```text
/// ⎡ L ⎤   ⎡  0.401   0.650  -0.051 ⎤ ⎡ X ⎤
/// ⎢ M ⎥ = ⎢ -0.250   1.204   0.046 ⎥ ⎢ Y ⎥
/// ⎣ S ⎦   ⎣ -0.002   0.049   0.953 ⎦ ⎣ Z ⎦
/// ```
///
/// The resulting matrix is just the concatenation of these two matrices, to do
/// the conversion in one step.
///
/// [CIE 1931 XYZ]: https://en.wikipedia.org/wiki/CIE_1931_color_space
/// [CAM16 standard matrix]: https://en.wikipedia.org/wiki/LMS_color_space
static RGB_TO_LMS: Mat3 = mat3(
    vec3(0.311692, 0.0905138, 0.00764433),
    vec3(0.652085, 0.901341, 0.0486554),
    vec3(0.0362225, 0.00814478, 0.943700),
);

/// The inverse of the [`RGB_TO_LMS`] matrix, converting from the LMS color
/// space back to RGB.
static LMS_TO_RGB: Mat3 = mat3(
    vec3(4.06305, -0.40791, -0.0118812),
    vec3(-2.93241, 1.40437, -0.0486532),
    vec3(-0.130646, 0.00353630, 1.0605344),
);

/// The [CIE 1931] *xy* chromaticity coordinates of the [D65 white point].
///
/// [CIE 1931]: https://en.wikipedia.org/wiki/CIE_1931_color_space
/// [D65 white point]: https://en.wikipedia.org/wiki/Standard_illuminant#D65_values
static D65_XY: Vec2 = vec2(0.31272, 0.32903);

/// The [D65 white point] in [LMS color space].
///
/// [LMS color space]: https://en.wikipedia.org/wiki/LMS_color_space
/// [D65 white point]: https://en.wikipedia.org/wiki/Standard_illuminant#D65_values
static D65_LMS: Vec3 = vec3(0.975538, 1.01648, 1.08475);

/// Mask bits (5-bit) for use in pipeline key bitfields.
pub const COLOR_TARGET_FORMAT_MASK_BITS: u32 = 0b11111;

/// Encode a [`TextureFormat`] as a 5-bit code for use in pipeline key bitfields.
///
/// Covers all WebGPU renderable and blendable texture formats. Some of them need optional features.
/// See <https://gpuweb.github.io/gpuweb/#plain-color-formats>.
#[inline]
pub fn texture_format_to_code(format: TextureFormat) -> Option<u8> {
    Some(match format {
        TextureFormat::R8Unorm => 0,
        TextureFormat::R8Snorm => 1,
        TextureFormat::Rg8Unorm => 2,
        TextureFormat::Rg8Snorm => 3,
        TextureFormat::Rgba8Unorm => 4,
        TextureFormat::Rgba8UnormSrgb => 5,
        TextureFormat::Rgba8Snorm => 6,
        TextureFormat::Bgra8Unorm => 7,
        TextureFormat::Bgra8UnormSrgb => 8,
        TextureFormat::R16Float => 11,
        TextureFormat::R16Unorm => 9,
        TextureFormat::R16Snorm => 10,
        TextureFormat::Rg16Float => 12,
        TextureFormat::Rg16Unorm => 13,
        TextureFormat::Rg16Snorm => 14,
        TextureFormat::Rgba16Float => 15,
        TextureFormat::Rgba16Unorm => 16,
        TextureFormat::Rgba16Snorm => 17,
        TextureFormat::R32Float => 18,
        TextureFormat::Rg32Float => 19,
        TextureFormat::Rgba32Float => 20,
        TextureFormat::Rgb10a2Unorm => 21,
        TextureFormat::Rg11b10Ufloat => 22,
        _ => return None,
    })
}

/// Decode a 5-bit code back into a [`TextureFormat`].
///
/// Inverse of [`texture_format_to_code`].
#[inline]
pub fn texture_format_from_code(code: u8) -> Option<TextureFormat> {
    Some(match code {
        0 => TextureFormat::R8Unorm,
        1 => TextureFormat::R8Snorm,
        2 => TextureFormat::Rg8Unorm,
        3 => TextureFormat::Rg8Snorm,
        4 => TextureFormat::Rgba8Unorm,
        5 => TextureFormat::Rgba8UnormSrgb,
        6 => TextureFormat::Rgba8Snorm,
        7 => TextureFormat::Bgra8Unorm,
        8 => TextureFormat::Bgra8UnormSrgb,
        11 => TextureFormat::R16Float,
        9 => TextureFormat::R16Unorm,
        10 => TextureFormat::R16Snorm,
        12 => TextureFormat::Rg16Float,
        13 => TextureFormat::Rg16Unorm,
        14 => TextureFormat::Rg16Snorm,
        15 => TextureFormat::Rgba16Float,
        16 => TextureFormat::Rgba16Unorm,
        17 => TextureFormat::Rgba16Snorm,
        18 => TextureFormat::R32Float,
        19 => TextureFormat::Rg32Float,
        20 => TextureFormat::Rgba32Float,
        21 => TextureFormat::Rgb10a2Unorm,
        22 => TextureFormat::Rg11b10Ufloat,
        _ => return None,
    })
}

pub struct ViewPlugin;

impl Plugin for ViewPlugin {
    fn build(&self, app: &mut App) {
        app
            // NOTE: windows.is_changed() handles cases where a window was resized
            .add_plugins((
                ExtractComponentPlugin::<Msaa>::default(),
                ExtractComponentPlugin::<OcclusionCulling>::default(),
                ExtractResourcePlugin::<ManualDisplayTargets>::default(),
                RenderVisibilityRangePlugin,
            ))
            .init_resource::<ManualDisplayTargets>();

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            // Without this, `extract_resource` inserts the resource through
            // `Commands`, too late for `extract_cameras` in the same frame.
            render_app.init_resource::<ManualDisplayTargets>();
            render_app.configure_sets(
                Render,
                ResolveCompositingSpaces
                    .in_set(RenderSystems::CreateViews)
                    .after(crate::camera::sort_cameras),
            );
            render_app.add_systems(
                Render,
                (
                    resolve_composition_spaces.in_set(ResolveCompositingSpaces),
                    // `TextureView`s need to be dropped before reconfiguring window surfaces.
                    clear_view_attachments
                        .in_set(RenderSystems::PrepareViews)
                        .before(create_surfaces),
                    cleanup_view_targets_for_resize
                        .in_set(RenderSystems::PrepareViews)
                        .before(create_surfaces),
                    prepare_view_attachments
                        .in_set(RenderSystems::PrepareViews)
                        .before(prepare_view_targets)
                        .after(prepare_windows),
                    prepare_view_targets
                        .in_set(RenderSystems::PrepareViews)
                        .after(prepare_windows)
                        .after(crate::render_asset::prepare_assets::<GpuImage>)
                        .ambiguous_with(crate::camera::sort_cameras), // doesn't use `sorted_camera_index_for_target`
                    prepare_view_uniforms.in_set(RenderSystems::PrepareResources),
                    collect_visible_cpu_culled_entities.in_set(RenderSystems::PrepareAssets),
                ),
            );
        }
    }

    fn finish(&self, app: &mut App) {
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_gpu_resource::<ViewUniforms>()
                .init_gpu_resource::<ViewTargetAttachments>();
        }
    }
}

/// Component for configuring the number of samples for [Multi-Sample Anti-Aliasing](https://en.wikipedia.org/wiki/Multisample_anti-aliasing)
/// for a [`Camera`].
///
/// Defaults to 4 samples. A higher number of samples results in smoother edges.
///
/// Some advanced rendering features may require that MSAA is disabled.
///
/// Note that the web currently only supports 1 or 4 samples.
#[derive(
    Component,
    Default,
    Clone,
    Copy,
    ExtractComponent,
    Reflect,
    PartialEq,
    PartialOrd,
    Eq,
    Hash,
    Debug,
)]
#[reflect(Component, Default, PartialEq, Hash, Debug)]
#[extract_app(RenderApp)]
pub enum Msaa {
    Off = 1,
    Sample2 = 2,
    #[default]
    Sample4 = 4,
    Sample8 = 8,
}

impl Msaa {
    #[inline]
    pub fn samples(&self) -> u32 {
        *self as u32
    }

    pub fn from_samples(samples: u32) -> Self {
        match samples {
            1 => Msaa::Off,
            2 => Msaa::Sample2,
            4 => Msaa::Sample4,
            8 => Msaa::Sample8,
            _ => panic!("Unsupported MSAA sample count: {samples}"),
        }
    }
}

/// Optionally enables a tonemapping shader that attempts to map linear input stimulus into a perceptually uniform image for a given [`Camera`] entity.
///
/// The tonemapping pass lives in `bevy_core_pipeline`. The type is defined in
/// `bevy_render` so render-world code can read it.
#[derive(
    Component, Debug, Hash, Clone, Copy, Reflect, Default, ExtractComponent, PartialEq, Eq,
)]
#[extract_component_filter(With<Camera>)]
#[reflect(Component, Debug, Hash, Default, PartialEq)]
#[extract_app(RenderApp)]
pub enum Tonemapping {
    /// Bypass tonemapping. No color grading, exposure, or dither applies.
    None,
    /// Identity tone curve. [`ColorGrading`], exposure, and [`DebandDither`]
    /// still apply. The output is unbounded display-linear.
    Linear,
    /// Suffers from lots hue shifting, brights don't desaturate naturally.
    /// Bright primaries and secondaries don't desaturate at all.
    Reinhard,
    /// Suffers from hue shifting. Brights don't desaturate much at all across the spectrum.
    ReinhardLuminance,
    /// Same base implementation that Godot 4.0 uses for Tonemap ACES.
    /// <https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl>
    /// Not neutral, has a very specific aesthetic, intentional and dramatic hue shifting.
    /// Bright greens and reds turn orange. Bright blues turn magenta.
    /// Significantly increased contrast. Brights desaturate across the spectrum.
    AcesFitted,
    /// By Troy Sobotka
    /// <https://github.com/sobotka/AgX>
    /// Very neutral. Image is somewhat desaturated when compared to other tonemappers.
    /// Little to no hue shifting. Subtle [Abney shifting](https://en.wikipedia.org/wiki/Abney_effect).
    /// NOTE: Requires the `tonemapping_luts` cargo feature.
    AgX,
    /// By Tomasz Stachowiak
    /// Has little hue shifting in the darks and mids, but lots in the brights. Brights desaturate across the spectrum.
    /// Is sort of between Reinhard and `ReinhardLuminance`. Conceptually similar to reinhard-jodie.
    /// Designed as a compromise if you want e.g. decent skin tones in low light, but can't afford to re-do your
    /// VFX to look good without hue shifting.
    SomewhatBoringDisplayTransform,
    /// Current Bevy default.
    /// By Tomasz Stachowiak
    /// <https://github.com/h3r2tic/tony-mc-mapface>
    /// Very neutral. Subtle but intentional hue shifting. Brights desaturate across the spectrum.
    /// Comment from author:
    /// Tony is a display transform intended for real-time applications such as games.
    /// It is intentionally boring, does not increase contrast or saturation, and stays close to the
    /// input stimulus where compression isn't necessary.
    /// Brightness-equivalent luminance of the input stimulus is compressed. The non-linearity resembles Reinhard.
    /// Color hues are preserved during compression, except for a deliberate [Bezold–Brücke shift](https://en.wikipedia.org/wiki/Bezold%E2%80%93Br%C3%BCcke_shift).
    /// To avoid posterization, selective desaturation is employed, with care to avoid the [Abney effect](https://en.wikipedia.org/wiki/Abney_effect).
    /// NOTE: Requires the `tonemapping_luts` cargo feature.
    #[default]
    TonyMcMapface,
    /// Default Filmic Display Transform from blender.
    /// Somewhat neutral. Suffers from hue shifting. Brights desaturate across the spectrum.
    /// NOTE: Requires the `tonemapping_luts` cargo feature.
    BlenderFilmic,
    /// Despite its name, it is not considered to be neutral.
    /// Highly saturated colors and tends to produce a very high contrast image.
    /// Suffers from significant [Abney shifting](https://en.wikipedia.org/wiki/Abney_effect), and tends to crush grays and desaturated colors.
    /// Designed for e-commerce to faithfully reproduce the colors of brand's logos when used with low brightness grayscale lighting.
    /// See [the KhronosGroup spec](https://github.com/KhronosGroup/ToneMapping/tree/main/PBR_Neutral) for more information.
    KhronosPbrNeutral,
}

impl Tonemapping {
    pub fn is_enabled(&self) -> bool {
        *self != Tonemapping::None
    }
}

/// Enables a debanding shader that applies dithering to mitigate color banding in the final image for a given [`Camera`] entity.
#[derive(
    Component, Debug, Hash, Clone, Copy, Reflect, Default, ExtractComponent, PartialEq, Eq,
)]
#[extract_component_filter(With<Camera>)]
#[reflect(Component, Debug, Hash, Default, PartialEq)]
#[extract_app(RenderApp)]
pub enum DebandDither {
    #[default]
    Disabled,
    Enabled,
}

/// An identifier for a view that is stable across frames.
///
/// We can't use [`Entity`] for this because render world entities aren't
/// stable, and we can't use just [`MainEntity`] because some main world views
/// extract to multiple render world views. For example, a directional light
/// extracts to one render world view per cascade, and a point light extracts to
/// one render world view per cubemap face. So we pair the main entity with an
/// *auxiliary entity* and a *subview index*, which *together* uniquely identify
/// a view in the render world in a way that's stable from frame to frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RetainedViewEntity {
    /// The main entity that this view corresponds to.
    pub main_entity: MainEntity,

    /// Another entity associated with the view entity.
    ///
    /// This is currently used for shadow cascades. If there are multiple
    /// cameras, each camera needs to have its own set of shadow cascades. Thus
    /// the light and subview index aren't themselves enough to uniquely
    /// identify a shadow cascade: we need the camera that the cascade is
    /// associated with as well. This entity stores that camera.
    pub auxiliary_entity: Option<MainEntity>,

    /// The index of the view corresponding to the entity.
    ///
    /// For example, for point lights that cast shadows, this is the index of
    /// the cubemap face (0 through 5 inclusive). For directional lights, this
    /// is the index of the cascade.
    pub subview_index: u32,
}

impl RetainedViewEntity {
    /// Creates a new [`RetainedViewEntity`] from the given main world entity,
    /// auxiliary main world entity, and subview index.
    ///
    /// See [`RetainedViewEntity::subview_index`] for an explanation of what
    /// `auxiliary_entity` and `subview_index` are.
    pub fn new(
        main_entity: MainEntity,
        auxiliary_entity: Option<MainEntity>,
        subview_index: u32,
    ) -> Self {
        Self {
            main_entity,
            auxiliary_entity,
            subview_index,
        }
    }
}

/// Describes a view in the render world.
///
/// Each entity in the main world can potentially extract to multiple views,
/// each of which have a [`RetainedViewEntity::subview_index`].
/// For instance, point lights with shadows extract to 6 subviews,
/// one for each side of the shadow cubemap.
/// [`Camera3d`](bevy_camera::Camera3d) extracts into a [`ExtractedView`]
/// and [`ExtractedCamera`] component.
#[derive(Component)]
pub struct ExtractedView {
    /// The entity in the main world corresponding to this render world view.
    pub retained_view_entity: RetainedViewEntity,
    /// Typically a column-major right-handed projection matrix, one of either:
    ///
    /// Perspective (infinite reverse z)
    /// ```text
    /// f = 1 / tan(fov_y_radians / 2)
    ///
    /// ⎡ f / aspect  0   0     0 ⎤
    /// ⎢          0  f   0     0 ⎥
    /// ⎢          0  0   0  near ⎥
    /// ⎣          0  0  -1     0 ⎦
    /// ```
    ///
    /// Orthographic
    /// ```text
    /// w = right - left
    /// h = top - bottom
    /// d = far - near
    /// cw = -right - left
    /// ch = -top - bottom
    ///
    /// ⎡ 2 / w      0      0   cw / w ⎤
    /// ⎢     0  2 / h      0   ch / h ⎥
    /// ⎢     0      0  1 / d  far / d ⎥
    /// ⎣     0      0      0        1 ⎦
    /// ```
    ///
    /// `clip_from_view[3][3] == 1.0` is the standard way to check if a projection is orthographic
    ///
    /// Glam matrices are column major, so for example getting the near plane of a perspective projection is `clip_from_view[3][2]`
    ///
    /// Custom projections are also possible however.
    pub clip_from_view: Mat4,
    pub world_from_view: GlobalTransform,
    // The view-projection matrix. When provided it is used instead of deriving it from
    // `projection` and `transform` fields, which can be helpful in cases where numerical
    // stability matters and there is a more direct way to derive the view-projection matrix.
    pub clip_from_world: Option<Mat4>,
    /// The [`TextureFormat`] this view will render to. Note that this may diverge from
    /// the [`RenderTarget`](bevy_camera::RenderTarget)'s texture format. Among other
    /// reasons, [`Hdr`](bevy_camera::Hdr) sets an the internal render target format
    /// override to ensure sufficient precision is present for lighting calculations.
    pub target_format: TextureFormat,
    // uvec4(origin.x, origin.y, width, height)
    pub viewport: UVec4,
    pub color_grading: ColorGrading,

    /// Whether to switch culling mode so that materials that request backface
    /// culling cull front faces, and vice versa.
    ///
    /// This is typically used for cameras that mirror the world that they
    /// render across a plane, because doing that flips the winding of each
    /// polygon.
    ///
    /// This setting doesn't affect materials that disable backface culling.
    pub invert_culling: bool,
}

impl ExtractedView {
    /// Creates a 3D rangefinder for a view
    pub fn rangefinder3d(&self) -> ViewRangefinder3d {
        ViewRangefinder3d::from_world_from_view(&self.world_from_view.affine())
    }

    /// Returns the viewport the main pass renders to, as
    /// `uvec4(origin.x, origin.y, width, height)`.
    ///
    /// This is [`ExtractedView::viewport`] with its size replaced by the
    /// [`MainPassResolutionOverride`], if there is one.
    pub fn main_pass_viewport(
        &self,
        resolution_override: Option<&MainPassResolutionOverride>,
    ) -> UVec4 {
        match resolution_override {
            Some(size) => self.viewport.xy().extend(size.x).extend(size.y),
            None => self.viewport,
        }
    }
}

/// Configures filmic color grading parameters to adjust the image appearance.
///
/// Color grading is applied just before tonemapping for a given [`Camera`]
/// entity, with the sole exception of the `post_saturation` value in
/// [`ColorGradingGlobal`], which is applied after tonemapping.
#[derive(Component, Reflect, Debug, Default, Clone, PartialEq)]
#[reflect(Component, Default, Debug, Clone, PartialEq)]
pub struct ColorGrading {
    /// Filmic color grading values applied to the image as a whole (as opposed
    /// to individual sections, like shadows and highlights).
    pub global: ColorGradingGlobal,

    /// Color grading values that are applied to the darker parts of the image.
    ///
    /// The cutoff points can be customized with the
    /// [`ColorGradingGlobal::midtones_range`] field.
    pub shadows: ColorGradingSection,

    /// Color grading values that are applied to the parts of the image with
    /// intermediate brightness.
    ///
    /// The cutoff points can be customized with the
    /// [`ColorGradingGlobal::midtones_range`] field.
    pub midtones: ColorGradingSection,

    /// Color grading values that are applied to the lighter parts of the image.
    ///
    /// The cutoff points can be customized with the
    /// [`ColorGradingGlobal::midtones_range`] field.
    pub highlights: ColorGradingSection,
}

/// Filmic color grading values applied to the image as a whole (as opposed to
/// individual sections, like shadows and highlights).
#[derive(Clone, Debug, Reflect, PartialEq)]
#[reflect(Default, Clone, PartialEq)]
pub struct ColorGradingGlobal {
    /// Exposure value (EV) offset, measured in stops.
    pub exposure: f32,

    /// An adjustment made to the [CIE 1931] chromaticity *x* value.
    ///
    /// Positive values make the colors redder. Negative values make the colors
    /// bluer. This has no effect on luminance (brightness).
    ///
    /// [CIE 1931]: https://en.wikipedia.org/wiki/CIE_1931_color_space#CIE_xy_chromaticity_diagram_and_the_CIE_xyY_color_space
    pub temperature: f32,

    /// An adjustment made to the [CIE 1931] chromaticity *y* value.
    ///
    /// Positive values make the colors more magenta. Negative values make the
    /// colors greener. This has no effect on luminance (brightness).
    ///
    /// [CIE 1931]: https://en.wikipedia.org/wiki/CIE_1931_color_space#CIE_xy_chromaticity_diagram_and_the_CIE_xyY_color_space
    pub tint: f32,

    /// An adjustment to the [hue], in radians.
    ///
    /// Adjusting this value changes the perceived colors in the image: red to
    /// yellow to green to blue, etc. It has no effect on the saturation or
    /// brightness of the colors.
    ///
    /// [hue]: https://en.wikipedia.org/wiki/HSL_and_HSV#Formal_derivation
    pub hue: f32,

    /// Saturation adjustment applied after tonemapping.
    /// Values below 1.0 desaturate, with a value of 0.0 resulting in a grayscale image
    /// with luminance defined by ITU-R BT.709
    /// Values above 1.0 increase saturation.
    pub post_saturation: f32,

    /// The luminance (brightness) ranges that are considered part of the
    /// "midtones" of the image.
    ///
    /// This affects which [`ColorGradingSection`]s apply to which colors. Note
    /// that the sections smoothly blend into one another, to avoid abrupt
    /// transitions.
    ///
    /// The default value is 0.2 to 0.7.
    pub midtones_range: Range<f32>,
}

/// The [`ColorGrading`] structure, packed into the most efficient form for the
/// GPU.
#[derive(Clone, Copy, Debug, ShaderType)]
pub struct ColorGradingUniform {
    pub balance: Mat3,
    pub saturation: Vec3,
    pub contrast: Vec3,
    pub gamma: Vec3,
    pub gain: Vec3,
    pub lift: Vec3,
    pub midtone_range: Vec2,
    pub exposure: f32,
    pub hue: f32,
    pub post_saturation: f32,
}

/// A section of color grading values that can be selectively applied to
/// shadows, midtones, and highlights.
#[derive(Reflect, Debug, Copy, Clone, PartialEq)]
#[reflect(Clone, PartialEq)]
pub struct ColorGradingSection {
    /// Values below 1.0 desaturate, with a value of 0.0 resulting in a grayscale image
    /// with luminance defined by ITU-R BT.709.
    /// Values above 1.0 increase saturation.
    pub saturation: f32,

    /// Adjusts the range of colors.
    ///
    /// A value of 1.0 applies no changes. Values below 1.0 move the colors more
    /// toward a neutral gray. Values above 1.0 spread the colors out away from
    /// the neutral gray.
    pub contrast: f32,

    /// A nonlinear luminance adjustment, mainly affecting the high end of the
    /// range.
    ///
    /// This is the *n* exponent in the standard [ASC CDL] formula for color
    /// correction:
    ///
    /// ```text
    /// out = (i × s + o)ⁿ
    /// ```
    ///
    /// [ASC CDL]: https://en.wikipedia.org/wiki/ASC_CDL#Combined_Function
    pub gamma: f32,

    /// A linear luminance adjustment, mainly affecting the middle part of the
    /// range.
    ///
    /// This is the *s* factor in the standard [ASC CDL] formula for color
    /// correction:
    ///
    /// ```text
    /// out = (i × s + o)ⁿ
    /// ```
    ///
    /// [ASC CDL]: https://en.wikipedia.org/wiki/ASC_CDL#Combined_Function
    pub gain: f32,

    /// A fixed luminance adjustment, mainly affecting the lower part of the
    /// range.
    ///
    /// This is the *o* term in the standard [ASC CDL] formula for color
    /// correction:
    ///
    /// ```text
    /// out = (i × s + o)ⁿ
    /// ```
    ///
    /// [ASC CDL]: https://en.wikipedia.org/wiki/ASC_CDL#Combined_Function
    pub lift: f32,
}

impl Default for ColorGradingGlobal {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            temperature: 0.0,
            tint: 0.0,
            hue: 0.0,
            post_saturation: 1.0,
            midtones_range: 0.2..0.7,
        }
    }
}

impl Default for ColorGradingSection {
    fn default() -> Self {
        Self {
            saturation: 1.0,
            contrast: 1.0,
            gamma: 1.0,
            gain: 1.0,
            lift: 0.0,
        }
    }
}

impl ColorGrading {
    /// Creates a new [`ColorGrading`] instance in which shadows, midtones, and
    /// highlights all have the same set of color grading values.
    pub fn with_identical_sections(
        global: ColorGradingGlobal,
        section: ColorGradingSection,
    ) -> ColorGrading {
        ColorGrading {
            global,
            highlights: section,
            midtones: section,
            shadows: section,
        }
    }

    /// Returns an iterator that visits the shadows, midtones, and highlights
    /// sections, in that order.
    pub fn all_sections(&self) -> impl Iterator<Item = &ColorGradingSection> {
        [&self.shadows, &self.midtones, &self.highlights].into_iter()
    }

    /// Applies the given mutating function to the shadows, midtones, and
    /// highlights sections, in that order.
    ///
    /// Returns an array composed of the results of such evaluation, in that
    /// order.
    pub fn all_sections_mut(&mut self) -> impl Iterator<Item = &mut ColorGradingSection> {
        [&mut self.shadows, &mut self.midtones, &mut self.highlights].into_iter()
    }
}

/// A resource, part of the render world, that stores the resolved origin for
/// LOD selection for shadow maps of point and spot lights.
#[derive(Default, Resource, Debug)]
pub struct RenderShadowLodOrigin(pub Vec3);

#[derive(Clone, ShaderType)]
pub struct ViewUniform {
    pub clip_from_world: Mat4,
    pub unjittered_clip_from_world: Mat4,
    pub world_from_clip: Mat4,
    pub world_from_view: Mat4,
    pub view_from_world: Mat4,
    /// Typically a column-major right-handed projection matrix, one of either:
    ///
    /// Perspective (infinite reverse z)
    /// ```text
    /// f = 1 / tan(fov_y_radians / 2)
    ///
    /// ⎡ f / aspect  0   0     0 ⎤
    /// ⎢          0  f   0     0 ⎥
    /// ⎢          0  0   0  near ⎥
    /// ⎣          0  0  -1     0 ⎦
    /// ```
    ///
    /// Orthographic
    /// ```text
    /// w = right - left
    /// h = top - bottom
    /// d = far - near
    /// cw = -right - left
    /// ch = -top - bottom
    ///
    /// ⎡ 2 / w      0      0   cw / w ⎤
    /// ⎢     0  2 / h      0   ch / h ⎥
    /// ⎢     0      0  1 / d  far / d ⎥
    /// ⎣     0      0      0        1 ⎦
    /// ```
    ///
    /// `clip_from_view[3][3] == 1.0` is the standard way to check if a projection is orthographic
    ///
    /// Glam matrices are column major, so for example getting the near plane of a perspective projection is `clip_from_view[3][2]`
    ///
    /// Custom projections are also possible however.
    pub clip_from_view: Mat4,
    pub view_from_clip: Mat4,
    pub world_position: Vec3,
    pub exposure: f32,
    /// Output viewport (x origin, y origin, width, height), in physical pixels.
    pub viewport: Vec4,
    /// Prepass and main pass viewport, before upscaling, in physical pixels.
    pub main_pass_viewport: Vec4,
    /// 6 world-space half spaces (normal: vec3, distance: f32) ordered left, right, top, bottom, near, far.
    /// The normal vectors point towards the interior of the frustum.
    /// A half space contains `p` if `normal.dot(p) + distance > 0.`
    pub frustum: [Vec4; 6],
    /// The world-space position of the camera used to resolve visibility
    /// ranges.
    ///
    /// This is the position of the camera itself, unless this view isn't
    /// associated with a camera, in which case it's the position of the primary
    /// camera.
    pub lod_view_world_position: Vec3,
    pub color_grading: ColorGradingUniform,
    pub mip_bias: f32,
    pub frame_count: u32,
}

#[derive(Resource)]
pub struct ViewUniforms {
    pub uniforms: DynamicUniformBuffer<ViewUniform>,
    last_buffer: Option<BufferId>,
    last_written: Vec<u8>,
    last_offsets: Vec<(Entity, u32)>,
    offsets: Vec<(Entity, u32)>,
}

impl FromWorld for ViewUniforms {
    fn from_world(world: &mut World) -> Self {
        let render_device = world.resource::<RenderDevice>();
        let alignment = DynamicUniformBuffer::<ViewUniform>::device_alignment(render_device);
        let mut uniforms = DynamicUniformBuffer::new_with_alignment(alignment);
        uniforms.set_label(Some("view_uniforms_buffer"));
        if render_device.limits().max_storage_buffers_per_shader_stage > 0 {
            uniforms.add_usages(BufferUsages::STORAGE);
        }

        Self {
            uniforms,
            last_buffer: None,
            last_written: Vec::new(),
            last_offsets: Vec::new(),
            offsets: Vec::new(),
        }
    }
}

#[derive(Component)]
pub struct ViewUniformOffset {
    pub offset: u32,
}

#[derive(Component, Clone)]
pub struct ViewTarget {
    main_textures: MainTargetTextures,
    main_texture_format: TextureFormat,
    /// 0 represents `main_textures.a`, 1 represents `main_textures.b`
    /// This is shared across view targets with the same render target
    main_texture: Arc<AtomicUsize>,
    /// The final output attachment this view will present to, if available.
    out_texture: Option<OutputColorAttachment>,
    /// Describes `out_texture` until its deferred swap chain texture is acquired.
    deferred_output: Option<DeferredOutput>,
}

/// The size and view format of a swap chain texture that is acquired after preparation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DeferredOutput {
    pub(crate) size: UVec2,
    pub(crate) view_format: TextureFormat,
}

/// Contains [`OutputColorAttachment`] used for each target present on any view in the current
/// frame, after being prepared by [`prepare_view_attachments`]. Users that want to override
/// the default output color attachment for a specific target can do so by adding a
/// [`OutputColorAttachment`] to this resource before [`prepare_view_targets`] is called.
#[derive(Resource, Default, Deref, DerefMut)]
pub struct ViewTargetAttachments {
    #[deref]
    attachments: HashMap<NormalizedRenderTarget, OutputColorAttachment>,
    /// Targets whose attachment [`attach_deferred_outputs`] adds.
    deferred: HashMap<NormalizedRenderTarget, DeferredOutput>,
}

pub struct PostProcessWrite<'a> {
    pub source: &'a TextureView,
    pub source_texture: &'a Texture,
    pub destination: &'a TextureView,
    pub destination_texture: &'a Texture,
}

impl From<ColorGrading> for ColorGradingUniform {
    fn from(component: ColorGrading) -> Self {
        // Compute the balance matrix that will be used to apply the white
        // balance adjustment to an RGB color. Our general approach will be to
        // convert both the color and the developer-supplied white point to the
        // LMS color space, apply the conversion, and then convert back.
        //
        // First, we start with the CIE 1931 *xy* values of the standard D65
        // illuminant:
        // <https://en.wikipedia.org/wiki/Standard_illuminant#D65_values>
        //
        // We then adjust them based on the developer's requested white balance.
        let white_point_xy = D65_XY + vec2(-component.global.temperature, component.global.tint);

        // Convert the white point from CIE 1931 *xy* to LMS. First, we convert to XYZ:
        //
        //                  Y          Y
        //     Y = 1    X = ─ x    Z = ─ (1 - x - y)
        //                  y          y
        //
        // Then we convert from XYZ to LMS color space, using the CAM16 matrix
        // from <https://en.wikipedia.org/wiki/LMS_color_space#Later_CIECAMs>:
        //
        //     ⎡ L ⎤   ⎡  0.401   0.650  -0.051 ⎤ ⎡ X ⎤
        //     ⎢ M ⎥ = ⎢ -0.250   1.204   0.046 ⎥ ⎢ Y ⎥
        //     ⎣ S ⎦   ⎣ -0.002   0.049   0.953 ⎦ ⎣ Z ⎦
        //
        // The following formula is just a simplification of the above.

        let white_point_lms = vec3(0.701634, 1.15856, -0.904175)
            + (vec3(-0.051461, 0.045854, 0.953127)
                + vec3(0.452749, -0.296122, -0.955206) * white_point_xy.x)
                / white_point_xy.y;

        // Now that we're in LMS space, perform the white point scaling.
        let white_point_adjustment = Mat3::from_diagonal(D65_LMS / white_point_lms);

        // Finally, combine the RGB → LMS → corrected LMS → corrected RGB
        // pipeline into a single 3×3 matrix.
        let balance = LMS_TO_RGB * white_point_adjustment * RGB_TO_LMS;

        Self {
            balance,
            saturation: vec3(
                component.shadows.saturation,
                component.midtones.saturation,
                component.highlights.saturation,
            ),
            contrast: vec3(
                component.shadows.contrast,
                component.midtones.contrast,
                component.highlights.contrast,
            ),
            gamma: vec3(
                component.shadows.gamma,
                component.midtones.gamma,
                component.highlights.gamma,
            ),
            gain: vec3(
                component.shadows.gain,
                component.midtones.gain,
                component.highlights.gain,
            ),
            lift: vec3(
                component.shadows.lift,
                component.midtones.lift,
                component.highlights.lift,
            ),
            midtone_range: vec2(
                component.global.midtones_range.start,
                component.global.midtones_range.end,
            ),
            exposure: component.global.exposure,
            hue: component.global.hue,
            post_saturation: component.global.post_saturation,
        }
    }
}

/// Add this component to a camera to disable *indirect mode*.
///
/// Indirect mode, automatically enabled on supported hardware, allows Bevy to
/// offload transform and cull operations to the GPU, reducing CPU overhead.
/// Doing this, however, reduces the amount of control that your app has over
/// instancing decisions. In certain circumstances, you may want to disable
/// indirect drawing so that your app can manually instance meshes as it sees
/// fit. See the [`custom_shader_instancing` example](https://github.com/bevyengine/bevy/blob/latest/examples/shader_advanced/custom_shader_instancing.rs).
///
/// The vast majority of applications will not need to use this component, as it
/// generally reduces rendering performance.
///
/// Note: This component should only be added when initially spawning a camera. Adding
/// or removing after spawn can result in unspecified behavior.
#[derive(Component, Clone, Default)]
pub struct NoIndirectDrawing;

impl ViewTarget {
    /// Retrieve this target's main texture's color attachment.
    pub fn get_color_attachment(&self) -> RenderPassColorAttachment<'_> {
        if self.main_texture.load(Ordering::SeqCst) == 0 {
            self.main_textures.a.get_attachment()
        } else {
            self.main_textures.b.get_attachment()
        }
    }

    /// Retrieve this target's "unsampled" main texture's color attachment.
    pub fn get_unsampled_color_attachment(&self) -> RenderPassColorAttachment<'_> {
        if self.main_texture.load(Ordering::SeqCst) == 0 {
            self.main_textures.a.get_unsampled_attachment()
        } else {
            self.main_textures.b.get_unsampled_attachment()
        }
    }

    /// The "main" unsampled texture.
    pub fn main_texture(&self) -> &Texture {
        if self.main_texture.load(Ordering::SeqCst) == 0 {
            &self.main_textures.a.texture.texture
        } else {
            &self.main_textures.b.texture.texture
        }
    }

    /// The _other_ "main" unsampled texture.
    /// In most cases you should use [`Self::main_texture`] instead and never this.
    /// The textures will naturally be swapped when [`Self::post_process_write`] is called.
    ///
    /// A use case for this is to be able to prepare a bind group for all main textures
    /// ahead of time.
    pub fn main_texture_other(&self) -> &Texture {
        if self.main_texture.load(Ordering::SeqCst) == 0 {
            &self.main_textures.b.texture.texture
        } else {
            &self.main_textures.a.texture.texture
        }
    }

    /// The "main" unsampled texture.
    pub fn main_texture_view(&self) -> &TextureView {
        if self.main_texture.load(Ordering::SeqCst) == 0 {
            &self.main_textures.a.texture.default_view
        } else {
            &self.main_textures.b.texture.default_view
        }
    }

    /// The _other_ "main" unsampled texture view.
    /// In most cases you should use [`Self::main_texture_view`] instead and never this.
    /// The textures will naturally be swapped when [`Self::post_process_write`] is called.
    ///
    /// A use case for this is to be able to prepare a bind group for all main textures
    /// ahead of time.
    pub fn main_texture_other_view(&self) -> &TextureView {
        if self.main_texture.load(Ordering::SeqCst) == 0 {
            &self.main_textures.b.texture.default_view
        } else {
            &self.main_textures.a.texture.default_view
        }
    }

    /// The "main" sampled texture.
    pub fn sampled_main_texture(&self) -> Option<&Texture> {
        self.main_textures
            .a
            .resolve_target
            .as_ref()
            .map(|sampled| &sampled.texture)
    }

    /// The "main" sampled texture view.
    pub fn sampled_main_texture_view(&self) -> Option<&TextureView> {
        self.main_textures
            .a
            .resolve_target
            .as_ref()
            .map(|sampled| &sampled.default_view)
    }

    /// Currently bevy's main texture format can be:
    /// - If rendering to screen:
    ///   For HDR, it's `Rgba16Float`.
    ///   For LDR, it's `Rgba8Unorm` when [`CompositingSpace::Srgb`], otherwise `Rgba8UnormSrgb`.
    /// - If rendering to texture: the format is the same as texture view's format.
    #[inline]
    pub fn main_texture_format(&self) -> TextureFormat {
        self.main_texture_format
    }

    /// The final texture this view will render to.
    ///
    /// With [`DeferSwapChainAcquisition`], a window's texture
    /// is only available from [`RenderSystems::Render`].
    #[inline]
    pub fn out_texture(&self) -> Option<&TextureView> {
        self.out_texture.as_ref().map(|t| &t.view)
    }

    /// The final texture this view will render to, as a color attachment.
    pub fn out_texture_color_attachment(
        &self,
        clear_color: Option<LinearRgba>,
    ) -> Option<RenderPassColorAttachment<'_>> {
        self.out_texture
            .as_ref()
            .map(|t| t.get_attachment(clear_color))
    }

    /// Whether the final texture this view will render to needs to be presented.
    pub fn needs_present(&self) -> bool {
        self.out_texture
            .as_ref()
            .is_some_and(OutputColorAttachment::needs_present)
    }

    /// The format of the final texture this view will render to, if any.
    #[inline]
    pub fn out_texture_view_format(&self) -> Option<TextureFormat> {
        match &self.out_texture {
            Some(output) => Some(output.view_format),
            None => self.deferred_output.map(|output| output.view_format),
        }
    }

    /// The size of the texture behind [`Self::out_texture`], if any. This is the size of its mip 0,
    /// also when the output view selects a smaller mip. Known while preparing, also when the
    /// texture itself is acquired later.
    #[inline]
    pub fn out_texture_size(&self) -> Option<UVec2> {
        match &self.out_texture {
            Some(output) => {
                let texture = output.view.texture();
                Some(UVec2::new(texture.width(), texture.height()))
            }
            None => self.deferred_output.map(|output| output.size),
        }
    }

    /// This will start a new "post process write", which assumes that the caller
    /// will write the [`PostProcessWrite`]'s `source` to the `destination`.
    ///
    /// `source` is the "current" main texture. This will internally flip this
    /// [`ViewTarget`]'s main texture to the `destination` texture, so the caller
    /// _must_ ensure `source` is copied to `destination`, with or without modifications.
    /// Failing to do so will cause the current main texture information to be lost.
    pub fn post_process_write(&self) -> PostProcessWrite<'_> {
        let old_is_a_main_texture = self.main_texture.fetch_xor(1, Ordering::SeqCst);
        // if the old main texture is a, then the post processing must write from a to b
        if old_is_a_main_texture == 0 {
            self.main_textures.b.mark_as_cleared();
            PostProcessWrite {
                source: &self.main_textures.a.texture.default_view,
                source_texture: &self.main_textures.a.texture.texture,
                destination: &self.main_textures.b.texture.default_view,
                destination_texture: &self.main_textures.b.texture.texture,
            }
        } else {
            self.main_textures.a.mark_as_cleared();
            PostProcessWrite {
                source: &self.main_textures.b.texture.default_view,
                source_texture: &self.main_textures.b.texture.texture,
                destination: &self.main_textures.a.texture.default_view,
                destination_texture: &self.main_textures.a.texture.texture,
            }
        }
    }
}

pub trait CreatePostProcessBindGroup:
    Fn(&TextureView) -> (TextureViewId, BindGroup) + Copy
{
}

impl<T: Fn(&TextureView) -> (TextureViewId, BindGroup) + Copy> CreatePostProcessBindGroup for T {}

/// Used to create a [`PostProcessBindGroupCache`]
pub struct PostProcessBindGroupCacheBuilder<F>
where
    F: CreatePostProcessBindGroup,
{
    create_bind_group: F,
}

impl<F> PostProcessBindGroupCacheBuilder<F>
where
    F: CreatePostProcessBindGroup,
{
    /// Initializes the [`PostProcessBindGroupCacheBuilder`]
    ///
    /// The closure should create the bind group that contains the source texture of a post
    /// processing effect
    pub fn new(create_bind_group: F) -> Self {
        Self { create_bind_group }
    }

    /// Generates the bind group cache based on the `Self::create_bind_group` closure
    pub fn generate_bind_groups(&self, view_target: &ViewTarget) -> PostProcessBindGroupCache {
        PostProcessBindGroupCache::new(view_target, self.create_bind_group)
    }
}

/// Caches the bind groups for each main textures used when making a post processing effect
pub struct PostProcessBindGroupCache {
    a: (TextureViewId, BindGroup),
    b: (TextureViewId, BindGroup),
}

impl PostProcessBindGroupCache {
    /// Creates the bind group for both main textures used in post processing effects
    pub fn new<F: CreatePostProcessBindGroup>(
        view_target: &ViewTarget,
        create_bind_group: F,
    ) -> Self {
        Self {
            a: create_bind_group(view_target.main_texture_view()),
            b: create_bind_group(view_target.main_texture_other_view()),
        }
    }

    /// Determines if the bind groups need to be updated based on the main textures id
    ///
    /// If you have anything else that determines if the bind groups need to be
    /// updated you need to do it manually
    pub fn should_update(&self, view_target: &ViewTarget) -> bool {
        let (texture_a, _) = &self.a;
        if *texture_a != view_target.main_texture_view().id() {
            return true;
        }
        let (texture_b, _) = &self.b;
        *texture_b != view_target.main_texture_other_view().id()
    }

    /// Updates the bind group associated with each main textures
    ///
    /// Use the builder to get the callback used when creating the bind group
    pub fn update<F: CreatePostProcessBindGroup>(
        &mut self,
        view_target: &ViewTarget,
        builder: PostProcessBindGroupCacheBuilder<F>,
    ) {
        self.a = (builder.create_bind_group)(view_target.main_texture_view());
        self.b = (builder.create_bind_group)(view_target.main_texture_other_view());
    }

    /// Gets the bind group associated with the current main texture
    ///
    /// Generally, this will be the bind group associated with the source texture
    pub fn get_current_bind_group(&self, texture: &TextureView) -> &BindGroup {
        let (_, bind_group) = if self.a.0 == texture.id() {
            &self.a
        } else {
            &self.b
        };
        bind_group
    }
}

#[derive(Component)]
pub struct ViewDepthStencilTexture {
    pub attachment: DepthStencilAttachment,
}

impl ViewDepthStencilTexture {
    pub fn new(
        texture: CachedTexture,
        depth_clear_value: Option<f32>,
        stencil_clear_value: Option<u32>,
    ) -> Self {
        let attachment =
            DepthStencilAttachment::new(texture, None, depth_clear_value, stencil_clear_value);
        Self { attachment }
    }

    /// Like [`Self::new`], for a texture from `cache`, whose default view the attachment reuses.
    pub fn from_texture_cache(
        texture: CachedTexture,
        depth_clear_value: Option<f32>,
        stencil_clear_value: Option<u32>,
        cache: &TextureCache,
    ) -> Self {
        let attachment = DepthStencilAttachment::from_texture_cache(
            texture,
            None,
            depth_clear_value,
            stencil_clear_value,
            cache,
        );
        Self { attachment }
    }

    pub fn texture(&self) -> &Texture {
        &self.attachment.texture.texture
    }

    pub fn get_attachment(&self, store: StoreOp) -> RenderPassDepthStencilAttachment<'_> {
        self.attachment.get_attachment(store)
    }
}

type ViewUniformInput = (
    Entity,
    Option<&'static ExtractedCamera>,
    &'static ExtractedView,
    Option<&'static Frustum>,
    Option<&'static TemporalJitter>,
    Option<&'static MipBias>,
    Option<&'static MainPassResolutionOverride>,
    Option<&'static ViewUniformOffset>,
);

pub fn prepare_view_uniforms(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut view_uniforms: ResMut<ViewUniforms>,
    views: Query<ViewUniformInput>,
    frame_count: Res<FrameCount>,
    shadow_lod_origin: Option<Res<RenderShadowLodOrigin>>,
) {
    view_uniforms.update(
        &render_device,
        &render_queue,
        &views,
        &frame_count,
        shadow_lod_origin.as_deref(),
        Some(&mut commands),
    );
}

/// Updates view uniforms without running the render schedule. Returns whether bytes were
/// uploaded, or `None` if the schedule must repair the buffer or view offsets first.
pub fn write_view_uniform_if_changed(world: &mut World) -> Option<bool> {
    world.run_system_cached(update_direct_view_uniforms).ok()?
}

/// Reuses the render world's cached query state across direct frames.
fn update_direct_view_uniforms(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut view_uniforms: ResMut<ViewUniforms>,
    views: Query<ViewUniformInput>,
    frame_count: Res<FrameCount>,
    shadow_lod_origin: Option<Res<RenderShadowLodOrigin>>,
) -> Option<bool> {
    view_uniforms.update(
        &render_device,
        &render_queue,
        &views,
        &frame_count,
        shadow_lod_origin.as_deref(),
        None,
    )
}

impl ViewUniforms {
    /// Only the scheduled path can replace bindings or repair missing offsets.
    fn update(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        views: &Query<ViewUniformInput>,
        frame_count: &FrameCount,
        shadow_lod_origin: Option<&RenderShadowLodOrigin>,
        mut commands: Option<&mut Commands>,
    ) -> Option<bool> {
        self.uniforms.clear();
        self.offsets.clear();
        for input in views {
            let entity = input.0;
            let current = input.7;
            let uniform = build_view_uniform(input, views, frame_count, shadow_lod_origin);
            let offset = self.uniforms.push(&uniform);
            if current.is_none_or(|current| current.offset != offset) {
                commands
                    .as_mut()?
                    .entity(entity)
                    .insert(ViewUniformOffset { offset });
            }
            self.offsets.push((entity, offset));
        }
        let same_buffer = self.uniforms.can_reuse_buffer()
            && self.uniforms.buffer().map(|buffer| buffer.id()) == self.last_buffer;
        if commands.is_none() && (!same_buffer || self.offsets != self.last_offsets) {
            return None;
        }
        if self.offsets.is_empty() {
            self.last_offsets.clear();
            return Some(false);
        }
        if same_buffer
            && self.offsets == self.last_offsets
            && self.uniforms.staged_bytes() == self.last_written
        {
            return Some(false);
        }
        self.uniforms.write_buffer(device, queue);
        self.last_buffer = Some(self.uniforms.buffer()?.id());
        self.last_written.clear();
        self.last_written
            .extend_from_slice(self.uniforms.staged_bytes());
        self.last_offsets.clone_from(&self.offsets);
        Some(true)
    }
}

/// Computes the shader inputs shared by scheduled and direct rendering.
fn build_view_uniform(
    input: bevy_ecs::query::QueryItem<'_, '_, ViewUniformInput>,
    views: &Query<ViewUniformInput>,
    frame_count: &FrameCount,
    shadow_lod_origin: Option<&RenderShadowLodOrigin>,
) -> ViewUniform {
    let (
        _,
        extracted_camera,
        extracted_view,
        frustum,
        temporal_jitter,
        mip_bias,
        resolution_override,
        _,
    ) = input;
    let viewport = extracted_view.viewport.as_vec4();
    let main_pass_viewport = extracted_view
        .main_pass_viewport(resolution_override)
        .as_vec4();

    let unjittered_projection = extracted_view.clip_from_view;
    let mut clip_from_view = unjittered_projection;

    if let Some(temporal_jitter) = temporal_jitter {
        temporal_jitter.jitter_projection(&mut clip_from_view, main_pass_viewport.zw());
    }

    let view_from_clip = clip_from_view.inverse();
    let world_from_view = extracted_view.world_from_view.to_matrix();
    let view_from_world = world_from_view.inverse();

    let clip_from_world = if temporal_jitter.is_some() {
        clip_from_view * view_from_world
    } else {
        extracted_view
            .clip_from_world
            .unwrap_or_else(|| clip_from_view * view_from_world)
    };

    // Map Frustum type to shader array<vec4<f32>, 6>
    let frustum = frustum
        .map(|frustum| frustum.half_spaces.map(|h| h.normal_d()))
        .unwrap_or([Vec4::ZERO; 6]);

    // Determine the position of the camera used for resolving visibility
    // ranges (LODs).
    let lod_view_world_position = match (&extracted_camera, &shadow_lod_origin) {
        (Some(_), _) | (None, None) => {
            // If we're rendering a camera directly (i.e. we're not
            // rendering a shadow map), we use this camera's position as the
            // LOD view position.
            extracted_view.world_from_view.translation()
        }
        (None, Some(shadow_lod_origin))
            if extracted_view
                .retained_view_entity
                .auxiliary_entity
                .is_none() =>
        {
            // If this is a shadow map not associated with a camera (a point
            // light or spot light shadow map), use the shadow LOD origin.
            shadow_lod_origin.0
        }
        (None, Some(shadow_lod_origin)) => {
            // Otherwise, if we're rendering a shadow map that is associated
            // with a camera (i.e. a directional light shadow map, at
            // present), we use the position of that camera as the LOD view
            // position. This ensures that each rendered object has a shadow
            // and that no invisible objects have shadows.
            match extracted_view
                .retained_view_entity
                .auxiliary_entity
                .and_then(|entity| views.get(*entity).ok())
            {
                Some((_, _, camera_view, ..)) => camera_view.world_from_view.translation(),
                None => shadow_lod_origin.0,
            }
        }
    };

    ViewUniform {
        clip_from_world,
        unjittered_clip_from_world: unjittered_projection * view_from_world,
        world_from_clip: world_from_view * view_from_clip,
        world_from_view,
        view_from_world,
        clip_from_view,
        view_from_clip,
        world_position: extracted_view.world_from_view.translation(),
        exposure: extracted_camera
            .map(|c| c.exposure)
            .unwrap_or_else(|| Exposure::default().exposure()),
        viewport,
        main_pass_viewport,
        frustum,
        lod_view_world_position,
        color_grading: extracted_view.color_grading.clone().into(),
        mip_bias: mip_bias.unwrap_or(&MipBias(0.0)).0,
        frame_count: frame_count.0,
    }
}

#[derive(Clone)]
struct MainTargetTextures {
    a: ColorAttachment,
    b: ColorAttachment,
    /// 0 represents `main_textures.a`, 1 represents `main_textures.b`
    /// This is shared across view targets with the same render target
    main_texture: Arc<AtomicUsize>,
}

/// Prepares the view target [`OutputColorAttachment`] for each view in the current frame.
pub fn prepare_view_attachments(
    images: Res<RenderAssets<GpuImage>>,
    manual_texture_views: Res<ManualTextureViews>,
    cameras: Query<&ExtractedCamera>,
    mut view_target_attachments: ResMut<ViewTargetAttachments>,
    windows: Query<(MainEntity, &ExtractedWindow)>,
    surfaces: Query<(MainEntity, &SurfaceData)>,
) {
    let ViewTargetAttachments {
        attachments,
        deferred,
    } = &mut *view_target_attachments;
    for camera in cameras.iter() {
        let Some(target) = &camera.target else {
            continue;
        };

        if matches!(camera.output_mode, bevy_camera::CameraOutputMode::Skip) {
            continue;
        }

        match attachments.entry(target.clone()) {
            Entry::Occupied(_) => {}
            Entry::Vacant(entry) => {
                let Some(attachment) = target
                    .get_texture_view(&windows, &images, &manual_texture_views)
                    .cloned()
                    .zip(target.get_texture_view_format(&windows, &images, &manual_texture_views))
                    .map(|(view, format)| OutputColorAttachment::new(view.clone(), format))
                else {
                    if let NormalizedRenderTarget::Window(window) = target
                        && let Some((_, surface)) =
                            surfaces.iter().find(|(e, _)| *e == window.entity())
                        && let Some(output) = surface.deferred_output()
                    {
                        deferred.insert(target.clone(), output);
                    }
                    continue;
                };
                entry.insert(attachment);
            }
        };
    }
}

/// Clears the view target [`OutputColorAttachment`]s.
pub fn clear_view_attachments(mut view_target_attachments: ResMut<ViewTargetAttachments>) {
    view_target_attachments.clear();
    view_target_attachments.deferred.clear();
}

/// Gives views waiting for a deferred swap chain texture their output. A view whose window has no
/// texture this frame loses its [`ViewTarget`], as in [`prepare_view_targets`].
pub(crate) fn attach_deferred_outputs(
    mut commands: Commands,
    mut view_target_attachments: ResMut<ViewTargetAttachments>,
    windows: Query<(MainEntity, &ExtractedWindow)>,
    mut view_targets: Query<(Entity, &ExtractedCamera, &mut ViewTarget)>,
) {
    if view_target_attachments.deferred.is_empty() {
        return;
    }
    let ViewTargetAttachments {
        attachments,
        deferred,
    } = &mut *view_target_attachments;
    for (target, output) in deferred.drain() {
        if let NormalizedRenderTarget::Window(window) = &target
            && let Some((_, window)) = windows.iter().find(|(e, _)| *e == window.entity())
            && let Some(view) = &window.swap_chain_texture_view
        {
            attachments
                .entry(target)
                .or_insert_with(|| OutputColorAttachment::new(view.clone(), output.view_format));
        }
    }

    for (entity, camera, mut view_target) in &mut view_targets {
        if view_target.deferred_output.is_none() {
            continue;
        }
        let output = camera.target.as_ref().and_then(|t| attachments.get(t));
        if output.is_none() && !matches!(camera.clear_color, ClearColorConfig::None) {
            commands.entity(entity).try_remove::<ViewTarget>();
        }
        view_target.out_texture = output.cloned();
        view_target.deferred_output = None;
    }
}

pub fn cleanup_view_targets_for_resize(
    mut commands: Commands,
    windows: Query<(MainEntity, &ExtractedWindow, Option<&SurfaceData>)>,
    cameras: Query<(Entity, &ExtractedCamera), With<ViewTarget>>,
    render_device: Res<RenderDevice>,
) {
    for (entity, camera) in &cameras {
        if let Some(NormalizedRenderTarget::Window(window_ref)) = &camera.target
            && let Some((_, window, surface)) =
                windows.iter().find(|(e, _, _)| *e == window_ref.entity())
            && (window.size_changed
                || window.present_mode_changed
                || window.color_space_request_changed
                || surface.is_some_and(SurfaceData::needs_reconfiguration))
        {
            commands.entity(entity).remove::<ViewTarget>();
        }
    }

    // A disabled or retargeted camera can still hold the old back buffer.
    // A latency change alone leaves its main textures valid.
    let max_texture_dimension_2d = render_device.limits().max_texture_dimension_2d;
    if windows.iter().any(|(_, window, surface)| {
        window.is_drawable(max_texture_dimension_2d)
            && surface.is_some_and(|surface| surface.requires_configuration(window))
    }) {
        commands.queue(release_view_target_outputs);
    }
}

/// Drops the output view of every [`ViewTarget`], as one may hold a view of a window its camera no
/// longer targets. Lifts the default query filters, so no disabling component hides one.
fn release_view_target_outputs(world: &mut World) {
    let filters = world.remove_resource::<DefaultQueryFilters>();
    for mut view_target in world.query::<&mut ViewTarget>().iter_mut(world) {
        view_target.out_texture = None;
    }
    if let Some(filters) = filters {
        world.insert_resource(filters);
    }
}

/// The settings that decide which cameras share main textures. Cameras with
/// equal keys share one allocation in [`prepare_view_targets`], and
/// [`resolve_composition_spaces`] groups them the same way.
///
/// [`CameraMainTextureUsages`] isn't part of the key, because render world
/// systems can add usages after [`resolve_composition_spaces`] runs.
type MainTextureKey = (Option<NormalizedRenderTarget>, TextureFormat, Msaa);

fn main_texture_key(camera: &ExtractedCamera, view: &ExtractedView, msaa: Msaa) -> MainTextureKey {
    (camera.target.clone(), view.target_format, msaa)
}

/// Returns the alternate sRGB or UNORM view format of a main texture. Empty where `wgpu` rejects
/// view formats: without [`DownlevelFlags::VIEW_FORMATS`], and on transient attachments.
fn main_texture_view_formats(
    format: TextureFormat,
    usage: TextureUsages,
    downlevel_flags: DownlevelFlags,
) -> &'static [TextureFormat] {
    if !downlevel_flags.contains(DownlevelFlags::VIEW_FORMATS)
        || usage.contains(TextureUsages::TRANSIENT_ATTACHMENT)
    {
        return &[];
    }
    match format {
        TextureFormat::Bgra8Unorm => &[TextureFormat::Bgra8UnormSrgb],
        TextureFormat::Rgba8Unorm => &[TextureFormat::Rgba8UnormSrgb],
        TextureFormat::Bgra8UnormSrgb => &[TextureFormat::Bgra8Unorm],
        TextureFormat::Rgba8UnormSrgb => &[TextureFormat::Rgba8Unorm],
        _ => &[],
    }
}

pub fn prepare_view_targets(
    mut commands: Commands,
    clear_color_global: Res<ClearColor>,
    render_adapter: Option<Res<RenderAdapter>>,
    render_device: Res<RenderDevice>,
    mut texture_cache: ResMut<TextureCache>,
    cameras: Query<(
        Entity,
        &ExtractedCamera,
        &ExtractedView,
        &CameraMainTextureUsages,
        &Msaa,
        Option<&ResolvedCompositingSpace>,
    )>,
    stale_view_targets: Query<Entity, (With<ViewTarget>, Without<ExtractedCamera>)>,
    view_target_attachments: Res<ViewTargetAttachments>,
    mut main_texture_atomics: Local<HashMap<MainTextureKey, Weak<AtomicUsize>>>,
) {
    for entity in &stale_view_targets {
        commands.entity(entity).remove::<ViewTarget>();
    }

    main_texture_atomics.retain(|_, weak| weak.strong_count() > 0);

    let mut usages = HashMap::new();
    for (_, camera, view, texture_usage, msaa, _) in cameras.iter() {
        *usages
            .entry(main_texture_key(camera, view, *msaa))
            .or_insert(TextureUsages::empty()) |= texture_usage.0;
    }

    // Without an adapter, assume no optional capabilities.
    let downlevel_flags = render_adapter.map_or(DownlevelFlags::empty(), |adapter| {
        adapter.get_downlevel_capabilities().flags
    });
    let mut textures = <HashMap<_, _>>::default();
    for (entity, camera, view, _, msaa, resolved_space) in cameras.iter() {
        let Some(target_size) = camera.physical_target_size else {
            // If we don't have a target size, we can't create the main texture and have to bail
            commands.entity(entity).try_remove::<ViewTarget>();
            continue;
        };

        let out_attachment = camera
            .target
            .as_ref()
            .and_then(|target| view_target_attachments.get(target));
        let deferred_output = match (&camera.target, out_attachment) {
            (Some(target), None) => view_target_attachments.deferred.get(target).copied(),
            _ => None,
        };

        // If we have no output and the camera is set to clear, we can skip rendering
        // entirely.
        if out_attachment.is_none()
            && deferred_output.is_none()
            && !matches!(camera.clear_color, ClearColorConfig::None)
        {
            commands.entity(entity).try_remove::<ViewTarget>();
            continue;
        }

        let main_texture_format = view.target_format;

        let clear_color = match camera.clear_color {
            ClearColorConfig::Custom(color) => Some(color),
            ClearColorConfig::None => None,
            _ => Some(clear_color_global.0),
        };

        // Convert clear color to the format expected by the main texture
        let resolved_space = ResolvedCompositingSpace::space(resolved_space);
        let converted_clear_color: Option<WgpuColor> =
            clear_color.map(|color| match resolved_space {
                // If main texture stores Oklab or Srgb, convert Color to it for correct clear.
                Some(CompositingSpace::Oklab) => Oklaba::from(color).into(),
                Some(CompositingSpace::Srgb) => Srgba::from(color).into(),
                Some(CompositingSpace::Linear) | None => LinearRgba::from(color).into(),
            });

        let key = main_texture_key(camera, view, *msaa);
        let (a, b, sampled, main_texture) = textures.entry(key.clone()).or_insert_with(|| {
            let descriptor = TextureDescriptor {
                label: None,
                size: target_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: main_texture_format,
                usage: usages[&key],
                view_formats: main_texture_view_formats(
                    main_texture_format,
                    usages[&key],
                    downlevel_flags,
                ),
                texture_binding_view_dimension: None,
            };
            let a = texture_cache.get(
                &render_device,
                TextureDescriptor {
                    label: Some("main_texture_a"),
                    ..descriptor
                },
            );
            let b = texture_cache.get(
                &render_device,
                TextureDescriptor {
                    label: Some("main_texture_b"),
                    ..descriptor
                },
            );
            let sampled = if msaa.samples() > 1 {
                let sampled = texture_cache.get(
                    &render_device,
                    TextureDescriptor {
                        label: Some("main_texture_sampled"),
                        size: target_size.to_extents(),
                        mip_level_count: 1,
                        sample_count: msaa.samples(),
                        dimension: TextureDimension::D2,
                        format: main_texture_format,
                        usage: TextureUsages::RENDER_ATTACHMENT,
                        view_formats: descriptor.view_formats,
                        texture_binding_view_dimension: descriptor.texture_binding_view_dimension,
                    },
                );
                Some(sampled)
            } else {
                None
            };
            // re-use the same atomics frame to frame for views with the same main texture
            // to ensure post process writes persist through msaa writeback
            let main_texture = match main_texture_atomics.entry(key) {
                Entry::Occupied(e) => e
                    .get()
                    .upgrade()
                    .expect("dead weaks were pruned at top of system"),
                Entry::Vacant(e) => {
                    let arc = Arc::new(AtomicUsize::new(0));
                    e.insert(Arc::downgrade(&arc));
                    arc
                }
            };
            (a, b, sampled, main_texture)
        });

        let main_textures = MainTargetTextures {
            a: ColorAttachment::new(a.clone(), sampled.clone(), None, converted_clear_color),
            b: ColorAttachment::new(b.clone(), sampled.clone(), None, converted_clear_color),
            main_texture: main_texture.clone(),
        };

        commands.entity(entity).insert(ViewTarget {
            main_texture: main_textures.main_texture.clone(),
            main_textures,
            main_texture_format,
            out_texture: out_attachment.cloned(),
            deferred_output,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::create_dummy_renderer;
    use bevy_ecs::schedule::ScheduleLabel;
    use bevy_math::UVec2;
    use bevy_platform::future::block_on;
    use bevy_utils::default;
    use wgpu::{ErrorFilter, TextureViewDescriptor};

    #[test]
    fn direct_uniform_uploads_compare_bits_and_require_valid_offsets() {
        let mut test = TestView::new(TextureFormat::Rgba8Unorm, TRANSIENT, Msaa::Off);
        let world = &mut test.world;
        world.init_resource::<ViewUniforms>();
        world.init_resource::<FrameCount>();
        assert_eq!(write_view_uniform_if_changed(world), None);
        world.run_system_cached(prepare_view_uniforms).unwrap();
        assert_eq!(write_view_uniform_if_changed(world), Some(false));

        world.entity_mut(test.camera).insert(MipBias(-0.0));
        assert_eq!(write_view_uniform_if_changed(world), Some(true));
        assert_eq!(write_view_uniform_if_changed(world), Some(false));
        world.resource_mut::<FrameCount>().0 += 1;
        assert_eq!(write_view_uniform_if_changed(world), Some(true));

        world.entity_mut(test.camera).remove::<ViewUniformOffset>();
        assert_eq!(write_view_uniform_if_changed(world), None);
        world.run_system_cached(prepare_view_uniforms).unwrap();
        assert_eq!(write_view_uniform_if_changed(world), Some(false));
    }

    const SRGB_TO_UNORM: [(TextureFormat, TextureFormat); 2] = [
        (TextureFormat::Rgba8UnormSrgb, TextureFormat::Rgba8Unorm),
        (TextureFormat::Bgra8UnormSrgb, TextureFormat::Bgra8Unorm),
    ];

    const TRANSIENT: TextureUsages =
        TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TRANSIENT_ATTACHMENT);

    fn view_formats(format: TextureFormat) -> &'static [TextureFormat] {
        main_texture_view_formats(
            format,
            CameraMainTextureUsages::default().0,
            DownlevelFlags::all(),
        )
    }

    /// Prepares the view target of one offscreen camera on the noop backend.
    struct TestView {
        world: World,
        schedule: Schedule,
        camera: Entity,
    }

    impl TestView {
        fn new(target_format: TextureFormat, usages: TextureUsages, msaa: Msaa) -> Self {
            let (_, adapter, device, queue) = create_dummy_renderer();
            let mut world = World::new();
            world.insert_resource(queue);
            world.insert_resource(adapter);
            world.insert_resource(device);
            world.init_resource::<ClearColor>();
            world.init_resource::<TextureCache>();
            world.init_resource::<ViewTargetAttachments>();
            let camera = world
                .spawn((
                    ExtractedCamera {
                        target: None,
                        physical_viewport_size: None,
                        physical_target_size: None,
                        viewport: None,
                        schedule: Render.intern(),
                        order: 0,
                        output_mode: default(),
                        msaa_writeback: default(),
                        // A camera without an output is only prepared if it does not clear.
                        clear_color: ClearColorConfig::None,
                        sorted_camera_index_for_target: 0,
                        exposure: 1.0,
                        hdr: false,
                        tonemap_in_shader: false,
                    },
                    ExtractedView {
                        retained_view_entity: RetainedViewEntity::new(
                            Entity::PLACEHOLDER.into(),
                            None,
                            0,
                        ),
                        clip_from_view: default(),
                        world_from_view: default(),
                        clip_from_world: None,
                        target_format,
                        viewport: default(),
                        color_grading: default(),
                        invert_culling: false,
                    },
                    CameraMainTextureUsages(usages),
                    msaa,
                ))
                .id();
            let mut schedule = Schedule::default();
            schedule.add_systems(prepare_view_targets);
            Self {
                world,
                schedule,
                camera,
            }
        }

        /// Runs one frame at `size`. Panics if `wgpu` rejects a main texture.
        fn prepare(&mut self, size: UVec2) -> &ViewTarget {
            self.world.resource_mut::<TextureCache>().update();
            self.world
                .get_mut::<ExtractedCamera>(self.camera)
                .unwrap()
                .physical_target_size = Some(size);
            self.schedule.run(&mut self.world);
            self.world.get::<ViewTarget>(self.camera).unwrap()
        }
    }

    /// sRGB main textures allow encoded views, and other formats keep the views they had.
    #[test]
    fn main_textures_allow_their_srgb_counterpart_as_a_view() {
        for (srgb, unorm) in SRGB_TO_UNORM {
            assert_eq!(view_formats(srgb), [unorm]);
            assert_eq!(view_formats(unorm), [srgb]);
        }
        for format in [
            TextureFormat::Rgba16Float,
            TextureFormat::Rgba32Float,
            TextureFormat::Rg11b10Ufloat,
            TextureFormat::Rgb10a2Unorm,
        ] {
            assert!(view_formats(format).is_empty(), "{format:?}");
        }
    }

    /// Adapters without view format support, such as WebGL2, reject textures that list any.
    #[test]
    fn main_textures_list_no_view_formats_on_unsupported_adapters() {
        let unsupported = DownlevelFlags::all().difference(DownlevelFlags::VIEW_FORMATS);
        for format in SRGB_TO_UNORM.into_iter().flat_map(|(a, b)| [a, b]) {
            let usage = CameraMainTextureUsages::default().0;
            assert!(
                main_texture_view_formats(format, usage, unsupported).is_empty(),
                "{format:?}"
            );
        }
    }

    /// Worlds without a [`RenderAdapter`] still prepare main textures, listing no view formats.
    #[test]
    fn main_textures_list_no_view_formats_without_an_adapter() {
        for (srgb, unorm) in SRGB_TO_UNORM {
            for (format, counterpart) in [(srgb, unorm), (unorm, srgb)] {
                let usages = CameraMainTextureUsages::default().0;
                let mut view = TestView::new(format, usages, Msaa::Off);
                view.world.remove_resource::<RenderAdapter>().unwrap();
                let texture = view.prepare(UVec2::new(4, 4)).main_texture().clone();

                let device = view.world.resource::<RenderDevice>().wgpu_device();
                let scope = device.push_error_scope(ErrorFilter::Validation);
                texture.create_view(&TextureViewDescriptor {
                    format: Some(counterpart),
                    ..default()
                });
                assert!(block_on(scope.pop()).is_some(), "{format:?}");
            }
        }
    }

    /// `wgpu` rejects transient attachments that list view formats.
    #[test]
    fn transient_main_textures_are_created_without_view_formats() {
        for format in SRGB_TO_UNORM.into_iter().flat_map(|(a, b)| [a, b]) {
            assert!(
                main_texture_view_formats(format, TRANSIENT, DownlevelFlags::all()).is_empty(),
                "{format:?}"
            );
            let mut view = TestView::new(format, TRANSIENT, Msaa::Off);
            let target = view.prepare(UVec2::new(4, 4));
            assert!(target.main_texture().usage().contains(TRANSIENT));
        }
    }

    /// Both main textures and the sampled one accept encoded views, before and after a post
    /// process swap and a resize.
    #[test]
    fn srgb_main_textures_accept_encoded_views_across_swaps_and_resizes() {
        for (srgb, unorm) in SRGB_TO_UNORM {
            let encoded = TextureViewDescriptor {
                format: Some(unorm),
                ..default()
            };
            let usages = CameraMainTextureUsages::default().0;
            let mut view = TestView::new(srgb, usages, Msaa::Sample4);
            for size in [UVec2::new(4, 4), UVec2::new(8, 2)] {
                let target = view.prepare(size);
                assert_eq!(target.main_texture_format(), srgb);
                target.sampled_main_texture().unwrap().create_view(&encoded);

                let first = target.main_texture().id();
                target.main_texture().create_view(&encoded);
                let write = target.post_process_write();
                assert_eq!(write.source_texture.id(), first);
                assert_eq!(write.destination_texture.id(), target.main_texture().id());
                assert_ne!(target.main_texture().id(), first);

                let current = target.main_texture();
                current.create_view(&encoded);
                assert_eq!(current.format(), srgb);
                assert_eq!(current.size(), size.to_extents());
            }
        }
    }
}
