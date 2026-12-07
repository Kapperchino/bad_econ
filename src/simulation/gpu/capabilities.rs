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
pub(in crate::simulation) enum PlaneProfile {
    Wide,
    Unsuited,
}

impl PlaneProfile {
    pub const WIDTH: u32 = 32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub backend: Backend,
    pub platform: Platform,
    pub planes: PlaneSizes,
    pub plane_ops: PlaneOps,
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
        }
    }

    pub fn plane_width(self) -> PlaneWidth {
        self.planes.width()
    }

    pub(in crate::simulation) fn plane_profile(self, alignment: u32) -> PlaneProfile {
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
