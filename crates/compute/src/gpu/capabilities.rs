use cubecl::{client::Client, features::Plane};

pub const SIMDGROUP_WIDTH: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Metal,
    Wgpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Platform {
    MetalSimdgroups,
    Metal,
    Wgpu,
}

impl Platform {
    fn new(backend: Backend, planes: PlaneWidth) -> Self {
        match (backend, planes) {
            (Backend::Metal, PlaneWidth::Fixed(SIMDGROUP_WIDTH)) => Self::MetalSimdgroups,
            (Backend::Metal, _) => Self::Metal,
            (Backend::Wgpu, _) => Self::Wgpu,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneWidth {
    Fixed(u32),
    Varying,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneSizes {
    pub min: u32,
    pub max: u32,
}

impl PlaneSizes {
    pub fn width(self) -> PlaneWidth {
        match self.min == self.max {
            true => PlaneWidth::Fixed(self.min),
            false => PlaneWidth::Varying,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneOps {
    Supported,
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneProfile {
    Wide,
    Unsuited,
}

impl PlaneProfile {
    pub const WIDTH: u32 = SIMDGROUP_WIDTH;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedMemory {
    Reused,
    Separate,
}

impl SharedMemory {
    fn new(backend: Backend, client: &Client) -> Self {
        match (backend, client.name().contains("wgsl")) {
            (Backend::Metal, _) | (Backend::Wgpu, false) => Self::Reused,
            (Backend::Wgpu, true) => Self::Separate,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub backend: Backend,
    pub platform: Platform,
    pub planes: PlaneSizes,
    pub plane_ops: PlaneOps,
    pub shared_memory: SharedMemory,
}

impl Capabilities {
    pub fn new(backend: Backend, client: &Client) -> Self {
        let properties = client.properties();
        let planes = PlaneSizes {
            min: properties.hardware.plane_size_min,
            max: properties.hardware.plane_size_max,
        };
        Self {
            backend,
            platform: Platform::new(backend, planes.width()),
            planes,
            plane_ops: match properties.features.plane.contains(Plane::Ops) {
                true => PlaneOps::Supported,
                false => PlaneOps::Unsupported,
            },
            shared_memory: SharedMemory::new(backend, client),
        }
    }

    pub fn live_columns(self) -> usize {
        match (self.shared_memory, self.plane_ops, self.plane_width()) {
            (SharedMemory::Separate, ..) => 12,
            (SharedMemory::Reused, PlaneOps::Supported, PlaneWidth::Fixed(32)) => 24,
            _ => 16,
        }
    }

    pub fn plane_width(self) -> PlaneWidth {
        self.planes.width()
    }

    pub fn plane_profile(self, alignment: u32) -> PlaneProfile {
        match (
            self.plane_ops,
            self.plane_width(),
            alignment % PlaneProfile::WIDTH,
        ) {
            (PlaneOps::Supported, PlaneWidth::Fixed(PlaneProfile::WIDTH), 0) => PlaneProfile::Wide,
            _ => PlaneProfile::Unsuited,
        }
    }
}
