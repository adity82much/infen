//! Native Vulkan adapter discovery and strict selection policy.
use crate::{Error, Result};
mod device;
pub use device::VulkanDevice;
mod qwen;
pub(crate) use qwen::{VulkanModel, VulkanState, WeightSource};

/// Stable adapter information shown before model loading.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AdapterInfo {
    pub index: usize,
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub driver_info: String,
    pub device_type: wgpu::DeviceType,
    pub backend: wgpu::Backend,
}

impl std::fmt::Display for AdapterInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: {} (vendor={:#06x}, device={:#06x}, type={:?}, driver={} {}, backend={:?})",
            self.index,
            self.name,
            self.vendor,
            self.device,
            self.device_type,
            self.driver,
            self.driver_info,
            self.backend
        )
    }
}

/// Enumerate Vulkan only; no GL/DX/Metal adapter can enter this path.
pub fn adapters() -> Vec<AdapterInfo> {
    instance()
        .enumerate_adapters(wgpu::Backends::VULKAN)
        .into_iter()
        .enumerate()
        .map(|(index, adapter)| {
            let info = adapter.get_info();
            AdapterInfo {
                index,
                name: info.name,
                vendor: info.vendor,
                device: info.device,
                driver: info.driver,
                driver_info: info.driver_info,
                device_type: info.device_type,
                backend: info.backend,
            }
        })
        .collect()
}

/// Select a production adapter. CPU/software adapters are accepted only when
/// the caller explicitly opts into software validation.
pub fn select_adapter(
    index: Option<usize>,
    name: Option<&str>,
    allow_software: bool,
) -> Result<AdapterInfo> {
    let adapters = adapters();
    select_from(&adapters, index, name, allow_software)
}

fn select_from(
    adapters: &[AdapterInfo],
    index: Option<usize>,
    name: Option<&str>,
    allow_software: bool,
) -> Result<AdapterInfo> {
    if index.is_some() && name.is_some() {
        return Err(Error::InvalidConfig(
            "select a Vulkan adapter by index or name, not both".into(),
        ));
    }
    let selected = if let Some(index) = index {
        adapters.iter().find(|a| a.index == index)
    } else if let Some(name) = name {
        adapters.iter().find(|a| a.name.eq_ignore_ascii_case(name))
    } else {
        adapters
            .iter()
            .find(|a| a.vendor == 0x1002 && a.device_type == wgpu::DeviceType::DiscreteGpu)
            .or_else(|| {
                adapters
                    .iter()
                    .find(|a| a.device_type == wgpu::DeviceType::DiscreteGpu)
            })
    };
    let selected=selected.cloned().ok_or_else(||Error::InvalidConfig(if adapters.is_empty(){"no Vulkan adapters are available".into()}else{"requested Vulkan adapter was not found; use `infen devices` to list exact names and indices".into()}))?;
    if matches!(
        selected.device_type,
        wgpu::DeviceType::Cpu | wgpu::DeviceType::Other
    ) && !allow_software
    {
        return Err(Error::InvalidConfig(format!(
            "refusing software or unknown Vulkan adapter `{}` ({:?}); `--allow-software-vulkan` is for explicit testing only",
            selected.name, selected.device_type
        )));
    }
    Ok(selected)
}

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn info(index: usize, name: &str, vendor: u32, kind: wgpu::DeviceType) -> AdapterInfo {
        AdapterInfo {
            index,
            name: name.into(),
            vendor,
            device: index as u32,
            driver: "test".into(),
            driver_info: "test".into(),
            device_type: kind,
            backend: wgpu::Backend::Vulkan,
        }
    }
    #[test]
    fn prefers_discrete_amd_and_honors_exact_selection() {
        let a = vec![
            info(0, "Intel", 0x8086, wgpu::DeviceType::IntegratedGpu),
            info(1, "RX 6700S", 0x1002, wgpu::DeviceType::DiscreteGpu),
        ];
        assert_eq!(select_from(&a, None, None, false).unwrap().index, 1);
        assert_eq!(
            select_from(&a, None, Some("rx 6700s"), false)
                .unwrap()
                .index,
            1
        )
    }
    #[test]
    fn rejects_implicit_or_explicit_software_without_opt_in() {
        let a = vec![info(0, "lavapipe", 0, wgpu::DeviceType::Cpu)];
        assert!(select_from(&a, None, None, false).is_err());
        assert!(select_from(&a, Some(0), None, false).is_err());
        assert!(select_from(&a, Some(0), None, true).is_ok())
    }
    #[test]
    #[ignore = "requires an explicitly available Vulkan software adapter"]
    fn software_vulkan_gemv_differential() {
        let all = adapters();
        let Some(adapter) = all.iter().find(|a| a.device_type == wgpu::DeviceType::Cpu) else {
            panic!("no software Vulkan adapter")
        };
        let device = VulkanDevice::open(adapter).unwrap();
        let weights = [1., 2., 3., 4., -1., 0.5, 2., -2.];
        let actual = device.gemv(&weights, 2, 4, &[2., -1., 0.5, 3.]).unwrap();
        let expected = [
            1. * 2. + 2. * -1. + 3. * 0.5 + 4. * 3.,
            -1. * 2. + 0.5 * -1. + 2. * 0.5 + -2. * 3.,
        ];
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-6)
        }
    }
}
