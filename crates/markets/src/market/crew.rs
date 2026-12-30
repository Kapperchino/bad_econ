use super::stall::Stall;
use bad_econ_core::{
    bundle,
    groups::GroupMembers,
    table::{Ref, Unique},
};
use bad_econ_world::crowds::Standing;
use bad_econ_world::tables::Actor;
use cubecl::prelude::*;

#[bundle]
pub struct Crew {
    pub stall: Stall,
    crowd: GroupMembers<Standing>,
}

#[cube]
impl Crew {
    pub fn first(&self, row: u32) -> u32 {
        self.crowd.first(row)
    }

    pub fn past(&self, row: u32) -> u32 {
        self.crowd.past(row)
    }

    pub fn nth(&self, seat: u32) -> u32 {
        self.stall.first_buyer + self.crowd.member(seat).row()
    }

    pub(super) fn member(&self, seat: u32) -> Unique<Actor> {
        Unique::<Actor>::assume(Ref::<Actor>::new(self.nth(seat)))
    }

    pub fn members(&self, row: u32) -> u32 {
        self.crowd.count(row)
    }

    pub fn richest(&self, row: u32) -> u32 {
        self.nth(max(self.past(row), self.first(row) + 1) - 1)
    }

    pub fn leader(&self, row: u32) -> u32 {
        self.nth(self.first(row))
    }
}
