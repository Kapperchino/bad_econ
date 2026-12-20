mod employers;
mod rules;
mod workers;

use bad_econ_core::schedule::{Schedule, Series};
use bad_econ_domain::{Phase, labor::LaborRelations};
use bad_econ_world::subsystem::{Hosted, Placed, Slot};
use employers::*;
use rules::LaborRules;
use workers::*;

pub fn schedule<C: Hosted>(schedule: &mut Schedule<C>, policy: LaborRelations) {
    schedule
        .config::<LaborRules>(move |context: &mut C| {
            let day = context.world().clock.kernel_day()?;
            Ok(LaborRules::new(&policy, day).launch())
        })
        .transient::<Verdicts>(|context| {
            let config = &context.world().economy.config;
            (config.actors - config.first_firm) as usize * Verdicts::WORDS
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
