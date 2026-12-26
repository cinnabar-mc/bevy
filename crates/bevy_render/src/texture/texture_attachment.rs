use super::{CachedTexture, TextureCache};
use crate::render_resource::{TextureFormat, TextureView};
use alloc::sync::Arc;
use bevy_color::LinearRgba;
use core::sync::atomic::{AtomicBool, Ordering};
use wgpu::{
    Color as WgpuColor, LoadOp, Operations, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, StoreOp, TextureViewDescriptor,
};

/// A wrapper for a [`CachedTexture`] that is used as a [`RenderPassColorAttachment`].
#[derive(Clone)]
pub struct ColorAttachment {
    pub texture: CachedTexture,
    pub resolve_target: Option<CachedTexture>,
    pub previous_frame_texture: Option<CachedTexture>,
    clear_color: Option<WgpuColor>,
    is_first_call: Arc<AtomicBool>,
}

impl ColorAttachment {
    pub fn new(
        texture: CachedTexture,
        resolve_target: Option<CachedTexture>,
        previous_frame_texture: Option<CachedTexture>,
        clear_color: Option<WgpuColor>,
    ) -> Self {
        Self {
            texture,
            resolve_target,
            previous_frame_texture,
            clear_color,
            is_first_call: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Get this texture view as an attachment. The attachment will be cleared with a value of
    /// `clear_color` if this is the first time calling this function, otherwise it will be loaded.
    ///
    /// The returned attachment will always have writing enabled (`store: StoreOp::Load`).
    pub fn get_attachment(&self) -> RenderPassColorAttachment<'_> {
        if let Some(resolve_target) = self.resolve_target.as_ref() {
            let first_call = self.is_first_call.fetch_and(false, Ordering::SeqCst);

            RenderPassColorAttachment {
                view: &resolve_target.default_view,
                depth_slice: None,
                resolve_target: Some(&self.texture.default_view),
                ops: Operations {
                    load: match (self.clear_color, first_call) {
                        (Some(clear_color), true) => LoadOp::Clear(clear_color),
                        (None, _) | (Some(_), false) => LoadOp::Load,
                    },
                    store: StoreOp::Store,
                },
            }
        } else {
            self.get_unsampled_attachment()
        }
    }

    /// Get this texture view as an attachment, without the resolve target. The attachment will be cleared with
    /// a value of `clear_color` if this is the first time calling this function, otherwise it will be loaded.
    ///
    /// The returned attachment will always have writing enabled (`store: StoreOp::Load`).
    pub fn get_unsampled_attachment(&self) -> RenderPassColorAttachment<'_> {
        let first_call = self.is_first_call.fetch_and(false, Ordering::SeqCst);

        RenderPassColorAttachment {
            view: &self.texture.default_view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: match (self.clear_color, first_call) {
                    (Some(clear_color), true) => LoadOp::Clear(clear_color),
                    (None, _) | (Some(_), false) => LoadOp::Load,
                },
                store: StoreOp::Store,
            },
        }
    }

    pub(crate) fn mark_as_cleared(&self) {
        self.is_first_call.store(false, Ordering::SeqCst);
    }
}

#[derive(Clone)]
enum DepthStencilData {
    DepthOnly {
        depth_clear_value: Option<f32>,
        depth_is_first_call: Arc<AtomicBool>,
    },
    StencilOnly {
        stencil_clear_value: Option<u32>,
        stencil_is_first_call: Arc<AtomicBool>,
    },
    DepthStencil {
        depth_clear_value: Option<f32>,
        stencil_clear_value: Option<u32>,
        depth_is_first_call: Arc<AtomicBool>,
        stencil_is_first_call: Arc<AtomicBool>,
    },
}

/// Depth and stencil views of a depth texture.
///
/// Texture views with single depth or stencil aspect can be read in shaders.
/// Texture views with all aspect is renderable.
/// See <https://gpuweb.github.io/gpuweb/#depth-formats>
/// and <https://gpuweb.github.io/gpuweb/#abstract-opdef-renderable-texture-view>.
#[derive(Clone)]
pub enum DepthStencilViews {
    /// The texture only has depth aspect.
    DepthOnly { depth_view: TextureView },
    /// The texture only has stencil aspect.
    StencilOnly { stencil_view: TextureView },
    /// The texture has combined depth and stencil.
    DepthStencil {
        /// A texture view with both depth and stencil aspects, renderable, but can't be used as a binding resource.
        combined_view: TextureView,
        /// A texture view with depth only aspect, sample type `unfilterable-float` or `depth` in shaders, not renderable.
        depth_view: TextureView,
        /// A texture view with stencil only aspect, sample type `uint` in shaders, not renderable.
        stencil_view: TextureView,
    },
}

impl DepthStencilViews {
    /// Return [`DepthStencilViews::DepthStencil::depth_view`] or [`DepthStencilViews::DepthOnly::depth_view`] or `None`.
    pub fn depth_only_view(&self) -> Option<&TextureView> {
        match self {
            DepthStencilViews::DepthStencil { depth_view, .. }
            | DepthStencilViews::DepthOnly { depth_view } => Some(depth_view),
            DepthStencilViews::StencilOnly { .. } => None,
        }
    }

    /// Return [`DepthStencilViews::DepthStencil::stencil_view`] or [`DepthStencilViews::StencilOnly::stencil_view`] or `None`.
    pub fn stencil_only_view(&self) -> Option<&TextureView> {
        match self {
            DepthStencilViews::DepthOnly { .. } => None,
            DepthStencilViews::DepthStencil { stencil_view, .. }
            | DepthStencilViews::StencilOnly { stencil_view } => Some(stencil_view),
        }
    }

    /// Return [`DepthStencilViews::DepthStencil::combined_view`] or [`DepthStencilViews::DepthOnly::depth_view`] or [`DepthStencilViews::StencilOnly::stencil_view`].
    pub fn attachment_view(&self) -> &TextureView {
        match self {
            DepthStencilViews::DepthOnly { depth_view } => depth_view,
            DepthStencilViews::StencilOnly { stencil_view } => stencil_view,
            DepthStencilViews::DepthStencil { combined_view, .. } => combined_view,
        }
    }

    /// Create the appropriate views for a depth-stencil texture based on its texture format.
    ///
    /// With `reuse_default_view`, which callers pass only for a texture whose `default_view`
    /// [`TextureCache`] created with the default descriptor, the all-aspects attachment view, and
    /// for single-aspect formats the aspect view too, reuse it rather than creating a view every
    /// frame. A view created every frame makes Vulkan create and destroy a framebuffer for every
    /// pass that attaches it.
    fn from_texture(texture: &CachedTexture, reuse_default_view: bool) -> Self {
        let depth_view = || {
            texture.texture.create_view(&TextureViewDescriptor {
                aspect: wgpu::TextureAspect::DepthOnly,
                ..Default::default()
            })
        };

        let stencil_view = || {
            texture.texture.create_view(&TextureViewDescriptor {
                aspect: wgpu::TextureAspect::StencilOnly,
                ..Default::default()
            })
        };

        let all_aspects = |create: &dyn Fn() -> TextureView| {
            if reuse_default_view {
                texture.default_view.clone()
            } else {
                create()
            }
        };

        match texture.texture.format().channels() {
            wgpu_types::TextureChannel::DEPTH_STENCIL => DepthStencilViews::DepthStencil {
                combined_view: all_aspects(&|| {
                    texture
                        .texture
                        .create_view(&TextureViewDescriptor::default())
                }),
                depth_view: depth_view(),
                stencil_view: stencil_view(),
            },
            wgpu_types::TextureChannel::DEPTH => DepthStencilViews::DepthOnly {
                depth_view: all_aspects(&depth_view),
            },
            wgpu_types::TextureChannel::STENCIL => DepthStencilViews::StencilOnly {
                stencil_view: all_aspects(&stencil_view),
            },
            _ => {
                panic!(
                    "Can't create depth attachment. Texture format is not a depth-stencil format."
                )
            }
        }
    }
}

/// A wrapper for a [`CachedTexture`] that is used as a depth [`RenderPassDepthStencilAttachment`].
#[derive(Clone)]
pub struct DepthStencilAttachment {
    pub texture: CachedTexture,
    pub previous_frame_texture: Option<CachedTexture>,
    depth_stencil_view_attachment: DepthStencilViewAttachment,
    pub previous_frame_depth_stencil_views: Option<DepthStencilViews>,
}

impl DepthStencilAttachment {
    pub fn depth_stencil_views(&self) -> &DepthStencilViews {
        &self.depth_stencil_view_attachment.depth_stencil_views
    }

    /// Creates the attachment's views from `texture` and `previous_frame_texture`. Their
    /// `default_view`s are not trusted, so every view is created here; for textures from a
    /// [`TextureCache`], [`Self::from_texture_cache`] reuses them instead.
    pub fn new(
        texture: CachedTexture,
        previous_frame_texture: Option<CachedTexture>,
        depth_clear_value: Option<f32>,
        stencil_clear_value: Option<u32>,
    ) -> Self {
        Self::with_views(
            texture,
            previous_frame_texture,
            depth_clear_value,
            stencil_clear_value,
            |_| false,
        )
    }

    /// Like [`Self::new`], but reuses the default view of each texture `cache` created, so an
    /// attachment prepared every frame from the same cached texture attaches the same view.
    pub fn from_texture_cache(
        texture: CachedTexture,
        previous_frame_texture: Option<CachedTexture>,
        depth_clear_value: Option<f32>,
        stencil_clear_value: Option<u32>,
        cache: &TextureCache,
    ) -> Self {
        Self::with_views(
            texture,
            previous_frame_texture,
            depth_clear_value,
            stencil_clear_value,
            |texture| cache.created_default_view(texture),
        )
    }

    fn with_views(
        texture: CachedTexture,
        previous_frame_texture: Option<CachedTexture>,
        depth_clear_value: Option<f32>,
        stencil_clear_value: Option<u32>,
        reuse_default_view: impl Fn(&CachedTexture) -> bool,
    ) -> Self {
        let views = |texture: &CachedTexture| {
            DepthStencilViews::from_texture(texture, reuse_default_view(texture))
        };
        let depth_stencil_views = views(&texture);

        let previous_frame_depth_stencil_views = previous_frame_texture.as_ref().map(views);

        Self {
            texture,
            previous_frame_texture,
            depth_stencil_view_attachment: DepthStencilViewAttachment::new(
                depth_stencil_views,
                depth_clear_value,
                stencil_clear_value,
            ),
            previous_frame_depth_stencil_views,
        }
    }

    /// Get this texture view as an attachment. The attachment will be cleared with a value of
    /// `clear_value` if this is the first time calling this function with `store` == [`StoreOp::Store`],
    /// and a clear value was provided, otherwise it will be loaded.
    pub fn get_attachment(&self, store: StoreOp) -> RenderPassDepthStencilAttachment<'_> {
        self.depth_stencil_view_attachment.get_attachment(store)
    }

    /// Marks this depth attachment as unused this frame so that it'll be
    /// cleared at first use.
    pub fn prepare_for_new_frame(&self) {
        self.depth_stencil_view_attachment.prepare_for_new_frame();
    }
}

/// A wrapper for a [`TextureView`] that is used as a [`RenderPassDepthStencilAttachment`].
#[derive(Clone)]
pub struct DepthStencilViewAttachment {
    pub depth_stencil_views: DepthStencilViews,
    depth_stencil_data: DepthStencilData,
}

impl DepthStencilViewAttachment {
    pub fn new(
        depth_stencil_views: DepthStencilViews,
        depth_clear_value: Option<f32>,
        stencil_clear_value: Option<u32>,
    ) -> Self {
        let depth_stencil_data = match &depth_stencil_views {
            DepthStencilViews::DepthStencil { .. } => DepthStencilData::DepthStencil {
                depth_clear_value,
                stencil_clear_value,
                depth_is_first_call: Arc::new(AtomicBool::new(depth_clear_value.is_some())),
                stencil_is_first_call: Arc::new(AtomicBool::new(stencil_clear_value.is_some())),
            },
            DepthStencilViews::DepthOnly { .. } => DepthStencilData::DepthOnly {
                depth_clear_value,
                depth_is_first_call: Arc::new(AtomicBool::new(depth_clear_value.is_some())),
            },
            DepthStencilViews::StencilOnly { .. } => DepthStencilData::StencilOnly {
                stencil_clear_value,
                stencil_is_first_call: Arc::new(AtomicBool::new(stencil_clear_value.is_some())),
            },
        };
        Self {
            depth_stencil_views,
            depth_stencil_data,
        }
    }

    /// Get this texture view as an attachment. The attachment will be cleared with a value of
    /// `clear_value` if this is the first time calling this function with `store` == [`StoreOp::Store`],
    /// and a clear value was provided, otherwise it will be loaded.
    pub fn get_attachment(&self, store: StoreOp) -> RenderPassDepthStencilAttachment<'_> {
        match (&self.depth_stencil_data, &self.depth_stencil_views) {
            (
                DepthStencilData::DepthStencil {
                    depth_clear_value,
                    stencil_clear_value,
                    depth_is_first_call,
                    stencil_is_first_call,
                },
                DepthStencilViews::DepthStencil { combined_view, .. },
            ) => {
                let depth_is_first_call =
                    depth_is_first_call.fetch_and(store != StoreOp::Store, Ordering::Relaxed);
                let stencil_is_first_call =
                    stencil_is_first_call.fetch_and(store != StoreOp::Store, Ordering::Relaxed);
                RenderPassDepthStencilAttachment {
                    view: combined_view,
                    depth_ops: Some(Operations {
                        load: if depth_is_first_call {
                            // If first_call is true, then a clear value will always have been provided in the constructor
                            LoadOp::Clear(depth_clear_value.unwrap())
                        } else {
                            LoadOp::Load
                        },
                        store,
                    }),
                    stencil_ops: Some(Operations {
                        load: if stencil_is_first_call {
                            // If first_call is true, then a clear value will always have been provided in the constructor
                            LoadOp::Clear(stencil_clear_value.unwrap())
                        } else {
                            LoadOp::Load
                        },
                        store,
                    }),
                }
            }
            (
                DepthStencilData::DepthOnly {
                    depth_clear_value,
                    depth_is_first_call,
                },
                DepthStencilViews::DepthOnly { depth_view },
            ) => {
                let depth_is_first_call =
                    depth_is_first_call.fetch_and(store != StoreOp::Store, Ordering::Relaxed);
                RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(Operations {
                        load: if depth_is_first_call {
                            // If first_call is true, then a clear value will always have been provided in the constructor
                            LoadOp::Clear(depth_clear_value.unwrap())
                        } else {
                            LoadOp::Load
                        },
                        store,
                    }),
                    stencil_ops: None,
                }
            }
            (
                DepthStencilData::StencilOnly {
                    stencil_clear_value,
                    stencil_is_first_call,
                },
                DepthStencilViews::StencilOnly { stencil_view },
            ) => {
                let stencil_is_first_call =
                    stencil_is_first_call.fetch_and(store != StoreOp::Store, Ordering::Relaxed);
                RenderPassDepthStencilAttachment {
                    view: stencil_view,
                    depth_ops: None,
                    stencil_ops: Some(Operations {
                        load: if stencil_is_first_call {
                            // If first_call is true, then a clear value will always have been provided in the constructor
                            LoadOp::Clear(stencil_clear_value.unwrap())
                        } else {
                            LoadOp::Load
                        },
                        store,
                    }),
                }
            }

            _ => unreachable!("Mismatched depth stencil data and views"),
        }
    }

    /// Marks this depth attachment as unused this frame so that it'll be
    /// cleared at first use.
    pub fn prepare_for_new_frame(&self) {
        match &self.depth_stencil_data {
            DepthStencilData::DepthStencil {
                depth_is_first_call,
                stencil_is_first_call,
                ..
            } => {
                depth_is_first_call.store(true, Ordering::Relaxed);
                stencil_is_first_call.store(true, Ordering::Relaxed);
            }
            DepthStencilData::DepthOnly {
                depth_is_first_call,
                ..
            } => {
                depth_is_first_call.store(true, Ordering::Relaxed);
            }
            DepthStencilData::StencilOnly {
                stencil_is_first_call,
                ..
            } => {
                stencil_is_first_call.store(true, Ordering::Relaxed);
            }
        }
    }
}

/// A wrapper for a [`TextureView`] that is used as a [`RenderPassColorAttachment`] for a view
/// target's final output texture.
#[derive(Clone)]
pub struct OutputColorAttachment {
    pub view: TextureView,
    pub view_format: TextureFormat,
    is_first_call: Arc<AtomicBool>,
}

impl OutputColorAttachment {
    pub fn new(view: TextureView, view_format: TextureFormat) -> Self {
        Self {
            view,
            view_format,
            is_first_call: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Get this texture view as an attachment. The attachment will be cleared with a value of
    /// the provided `clear_color` if this is the first time calling this function, otherwise it
    /// will be loaded.
    pub fn get_attachment(&self, clear_color: Option<LinearRgba>) -> RenderPassColorAttachment<'_> {
        let first_call = self.is_first_call.fetch_and(false, Ordering::SeqCst);

        RenderPassColorAttachment {
            view: &self.view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: match (clear_color, first_call) {
                    (Some(clear_color), true) => LoadOp::Clear(clear_color.into()),
                    (None, _) | (Some(_), false) => LoadOp::Load,
                },
                store: StoreOp::Store,
            },
        }
    }

    /// Returns `true` if this attachment has been written to by a render pass.
    // we re-use is_first_call atomic to track usage, which assumes that calls to get_attachment
    // are always consumed by a render pass that writes to the attachment
    pub fn needs_present(&self) -> bool {
        !self.is_first_call.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{test_utils::create_dummy_device, texture::TextureCache};
    use wgpu::{Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages};

    fn depth_descriptor() -> TextureDescriptor<'static> {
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
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        }
    }

    /// A depth attachment prepared every frame from the same cached texture attaches the same
    /// view each time, so passes that use it keep their framebuffers.
    #[test]
    fn depth_attachments_reuse_the_cached_default_view() {
        let (device, _queue) = create_dummy_device();
        let mut cache = TextureCache::default();
        let texture = cache.get(&device, depth_descriptor());
        for _frame in 0..2 {
            let attachment = DepthStencilAttachment::from_texture_cache(
                texture.clone(),
                None,
                Some(0.0),
                None,
                &cache,
            );
            let views = attachment.depth_stencil_views();
            assert_eq!(views.attachment_view().id(), texture.default_view.id());
            assert_eq!(
                views.depth_only_view().map(TextureView::id),
                Some(texture.default_view.id())
            );
        }
    }

    /// A caller-built texture whose `default_view` is restricted to sampling cannot be attached,
    /// so neither constructor attaches it; each creates its own view.
    #[test]
    fn a_restricted_caller_view_is_never_attached() {
        let (device, _queue) = create_dummy_device();
        let texture = device.create_texture(&depth_descriptor());
        let restricted = texture.create_view(&TextureViewDescriptor {
            usage: Some(TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        });
        let caller = CachedTexture {
            texture,
            default_view: restricted.clone(),
        };
        let cache = TextureCache::default();
        for attachment in [
            DepthStencilAttachment::new(caller.clone(), Some(caller.clone()), Some(0.0), None),
            DepthStencilAttachment::from_texture_cache(
                caller.clone(),
                Some(caller.clone()),
                Some(0.0),
                None,
                &cache,
            ),
        ] {
            assert_ne!(
                attachment.depth_stencil_views().attachment_view().id(),
                restricted.id()
            );
            assert_ne!(
                attachment
                    .previous_frame_depth_stencil_views
                    .as_ref()
                    .unwrap()
                    .attachment_view()
                    .id(),
                restricted.id()
            );
        }
    }
}
