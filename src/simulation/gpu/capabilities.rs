use cubecl::{client::Client, features::Plane};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Metal,
    Wgpu,
    Other,
}

impl Backend {
    pub fn of(device: &cubecl::Device) -> Self {
        match device {
            cubecl::Device::Metal(_) => Self::Metal,
            cubecl::Device::Wgpu(_) => Self::Wgpu,
            _ => Self::Other,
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
    pub planes: PlaneSizes,
    pub plane_ops: PlaneOps,
}

impl Capabilities {
    pub fn new(cube: &cubecl::Device, client: &Client) -> Self {
        let properties = client.properties();
        Self {
            backend: Backend::of(cube),
            planes: PlaneSizes {
                min: properties.hardware.plane_size_min,
                max: properties.hardware.plane_size_max,
            },
            plane_ops: match properties.features.plane.contains(Plane::Ops) {
                true => PlaneOps::Supported,
                false => PlaneOps::Unsupported,
            },
        }
    }

    pub fn plane_width(self) -> PlaneWidth {
        self.planes.width()
    }

    pub fn fixed_planes(self, width: u32) -> bool {
        self.plane_width() == PlaneWidth::Fixed(width)
    }

    pub fn metal(self) -> bool {
        self.backend == Backend::Metal
    }

    pub fn metal_planes(self, width: u32) -> bool {
        self.metal() && self.fixed_planes(width)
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
