mod chapters;
mod employers;
mod rules;
mod workers;

use bad_econ_core::schedule::{Schedule, Series};
use bad_econ_domain::{Phase, labor::LaborRelations};
use bad_econ_world::{
    crews::{Staffing, settle_crews},
    subsystem::{Hosted, Placed, Slot},
};
use employers::*;
use rules::LaborRules;
use workers::*;

fn relations<C: Hosted>(staffing: Staffing) -> Series<C> {
    match staffing {
        Staffing::Households => Series::of(canvass_workers)
            .then(settle_disputes)
            .then(take_sides)
            .then(hold_inquests)
            .then(mourn),
        Staffing::Crews => Series::of(settle_crews)
            .then(canvass_crews)
            .then(settle_disputes)
            .then(take_crews_sides)
            .then(hold_inquests)
            .then(mourn_crews),
    }
}

pub fn schedule<C: Hosted>(schedule: &mut Schedule<C>, policy: LaborRelations, staffing: Staffing) {
    schedule
        .tune(move |context: &mut C| {
            let world = context.economy();
            Ok(LaborRules::new(
                &policy,
                world.moment.day,
                world.config().chapters,
            ))
        })
        .stage("labor_relations", relations(staffing))
        .within(Phase::Observation, Slot::Close);
}
