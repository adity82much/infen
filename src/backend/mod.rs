//! Optional accelerator backends.

#[cfg(feature = "vulkan")]
pub mod vulkan;

#[cfg(not(feature = "vulkan"))]
pub fn vulkan_unavailable() -> crate::Result<()> {
    Err(crate::Error::InvalidConfig(
        "Vulkan inference was requested, but this build lacks the `vulkan` feature; rebuild with `--features vulkan`".into(),
    ))
}
