//! Windows swap chain ownership during deferred presentation.

use bevy_window::RawHandleWrapper;

/// Extraction may despawn the window before the render tail starts. Each drawable
/// retains this owner, which drops the surface before releasing the native window.
pub(crate) struct PresentSurface {
    pub(crate) surface: wgpu::Surface<'static>,
    _window: RawHandleWrapper,
}

impl PresentSurface {
    /// Retains the handles used by create_surface_unsafe through the last present.
    pub(crate) fn new(surface: wgpu::Surface<'static>, window: &RawHandleWrapper) -> Self {
        Self {
            surface,
            _window: window.clone(),
        }
    }
}
