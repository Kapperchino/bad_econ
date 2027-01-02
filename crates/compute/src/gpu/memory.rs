use anyhow::{Context, Result};
use cubecl::wgpu::wgpu;
use serde::Serialize;
use std::fmt::Display;

const GIBIBYTE: u64 = 1024 * 1024 * 1024;
const GAME_BYTES: u64 = 2 * GIBIBYTE;
const SYSTEM_BYTES: u64 = 4 * GIBIBYTE;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum MemoryBudget {
    Dedicated { total_bytes: u64 },
    Shared { total_bytes: u64, limit_bytes: u64 },
    Fixed { bytes: u64 },
}

impl MemoryBudget {
    const UNREPORTED: Self = Self::Fixed {
        bytes: 4 * GIBIBYTE,
    };

    pub(super) fn gpu(adapter: &wgpu::Adapter) -> Self {
        reported_memory(adapter).unwrap_or(Self::UNREPORTED)
    }

    fn of_device(device_type: wgpu::DeviceType, device_bytes: u64) -> Self {
        match device_type {
            wgpu::DeviceType::DiscreteGpu => Self::Dedicated {
                total_bytes: device_bytes,
            },
            _ => Self::Shared {
                total_bytes: installed_memory(),
                limit_bytes: device_bytes,
            },
        }
    }

    pub fn bytes(self) -> u64 {
        match self {
            Self::Dedicated { total_bytes } => total_bytes.saturating_sub(GAME_BYTES),
            Self::Shared {
                total_bytes,
                limit_bytes,
            } => total_bytes
                .saturating_sub(GAME_BYTES + SYSTEM_BYTES)
                .min(limit_bytes),
            Self::Fixed { bytes } => bytes,
        }
    }

    pub fn admit_estimate(self, purpose: impl Display, bytes: u64) -> Result<()> {
        let budget = self.bytes();
        (bytes <= budget).then_some(()).with_context(|| {
            format!(
                "{purpose} needs an estimated {bytes} bytes, exceeding the device memory budget of {budget} bytes"
            )
        })
    }

    pub(crate) fn admit_usage(
        self,
        purpose: impl Display,
        usage: &cubecl::MemoryUsage,
        requested: u64,
    ) -> Result<()> {
        let budget = self.bytes();
        let cubecl::MemoryUsage {
            in_use_bytes,
            reserved_bytes,
            ..
        } = *usage;
        (reserved_bytes.saturating_add(requested) <= budget)
            .then_some(())
            .with_context(|| {
                format!(
                    "{purpose}: {requested} more bytes with {reserved_bytes} reserved and {in_use_bytes} active exceed the device memory budget of {budget} bytes"
                )
            })
    }
}

fn installed_memory() -> u64 {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    system.total_memory()
}

#[cfg(target_vendor = "apple")]
pub(super) fn metal_memory(
    device: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>,
) -> MemoryBudget {
    use objc2_metal::MTLDevice;

    let kind = match device.hasUnifiedMemory() {
        true => wgpu::DeviceType::IntegratedGpu,
        false => wgpu::DeviceType::DiscreteGpu,
    };
    MemoryBudget::of_device(kind, device.recommendedMaxWorkingSetSize())
}

fn reported_memory(adapter: &wgpu::Adapter) -> Option<MemoryBudget> {
    let info = adapter.get_info();
    match info.backend {
        #[cfg(target_vendor = "apple")]
        wgpu::Backend::Metal => unsafe { adapter.as_hal::<wgpu::hal::api::Metal>() }
            .map(|adapter| metal_memory(adapter.raw_device())),
        #[cfg(any(
            windows,
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "macos"
        ))]
        wgpu::Backend::Vulkan => vulkan_device_memory(adapter)
            .map(|bytes| MemoryBudget::of_device(info.device_type, bytes)),
        #[cfg(windows)]
        wgpu::Backend::Dx12 => unsafe { adapter.as_hal::<wgpu::hal::api::Dx12>() }
            .and_then(|adapter| {
                adapter
                    .raw_adapter()
                    .query_video_memory_info(
                        windows::Win32::Graphics::Dxgi::DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                    )
                    .ok()
            })
            .map(|memory| MemoryBudget::of_device(info.device_type, memory.Budget)),
        _ => None,
    }
}

#[cfg(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd",
    target_os = "macos"
))]
fn vulkan_device_memory(adapter: &wgpu::Adapter) -> Option<u64> {
    use ash::vk;

    let adapter = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }?;
    let instance = adapter.shared_instance().raw_instance();
    let memory =
        unsafe { instance.get_physical_device_memory_properties(adapter.raw_physical_device()) };
    memory.memory_heaps[..memory.memory_heap_count as usize]
        .iter()
        .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|heap| heap.size)
        .max()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_leaves_two_gibibytes_for_the_game() {
        let card = |gibibytes| {
            MemoryBudget::of_device(wgpu::DeviceType::DiscreteGpu, gibibytes * GIBIBYTE)
        };
        assert_eq!(card(8).bytes(), 6 * GIBIBYTE);
        assert_eq!(card(24).bytes(), 22 * GIBIBYTE);
        assert_eq!(card(1).bytes(), 0);
    }

    #[test]
    fn shared_memory_also_leaves_four_gibibytes_for_the_system() {
        let shared = |total, limit| MemoryBudget::Shared {
            total_bytes: total * GIBIBYTE,
            limit_bytes: limit * GIBIBYTE,
        };
        assert_eq!(shared(16, 12).bytes(), 10 * GIBIBYTE);
        assert_eq!(shared(64, 51).bytes(), 51 * GIBIBYTE);
    }
}
