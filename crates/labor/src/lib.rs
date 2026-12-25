mod employers;
mod rules;
mod strongholds;
mod workers;

use bad_econ_core::schedule::{Schedule, Series};
use bad_econ_domain::{Phase, labor::LaborRelations};
use bad_econ_world::subsystem::{Hosted, Placed, Slot};
use employers::*;
use rules::LaborRules;
use workers::*;

pub fn schedule<C: Hosted>(schedule: &mut Schedule<C>, policy: LaborRelations) {
    schedule
        .tune(move |context: &mut C| {
            let day = context.economy().moment.day;
            Ok(LaborRules::new(&policy, day))
        })
        .stage(
            "labor_relations",
            Series::of(canvass_workers)
                .then(settle_disputes)
                .then(take_sides)
                .then(hold_inquests)
                .then(mourn),
        )
        .within(Phase::Observation, Slot::Close);
}
