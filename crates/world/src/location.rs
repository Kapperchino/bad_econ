use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Location {
    pub x: u32,
    pub y: u32,
}

#[cube]
impl Location {
    pub fn new(x: u32, y: u32) -> Location {
        Location { x, y }
    }

    pub fn distance(&self, other: &Location) -> u32 {
        max(self.x, other.x) - min(self.x, other.x) + max(self.y, other.y) - min(self.y, other.y)
    }
}
