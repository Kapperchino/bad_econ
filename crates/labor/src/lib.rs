mod employers;
mod rules;
mod workers;

use bad_econ_compute::{
    parallel::scatter::ScatterGroups,
    system::{AsBufferArg, ITEMS, Sharing, SystemSet, Tiling},
};
use bad_econ_core::schedule::{HostStage, Schedule};
use bad_econ_domain::{Phase, labor::LaborRelations};
use bad_econ_world::{
    host::{EconomyHost, control, economy_config},
    subsystem::{Hosted, Placed, Slot},
};
use employers::*;
use rules::LaborRules;
use workers::*;

fn relate(host: &EconomyHost<'_>, rules: LaborRules) {
    let device = host.device();
    let config = host.config();
    let households = config.first_firm as usize;
    let firms = (config.actors - config.first_firm).max(1) as usize;
    let each_household = || Tiling::whole(ITEMS, households, device.workgroup());
    let each_firm = || Tiling::whole(ITEMS, firms, device.workgroup());
    let by_firm = || ScatterGroups::new(device, households, firms);

    let [roll, mood] = [by_firm(), by_firm()];
    host.dispatch::<_, CanvassInput>(canvass_workers, each_household(), |_| CanvassInputLaunch {
        rules: rules.launch(),
        roll: roll.buffer.buffer_arg(),
        mood: mood.buffer.buffer_arg(),
    });
    let [roll, mood] = [roll, mood].map(|groups| groups.sums(device));
    host.dispatch::<_, DisputeInput>(settle_disputes, each_firm(), |_| DisputeInputLaunch {
        rules: rules.launch(),
        roll: roll.buffer_arg(),
        mood: mood.buffer_arg(),
    });

    let toll = by_firm();
    host.dispatch::<_, SidesInput>(take_sides, each_household(), |_| SidesInputLaunch {
        rules: rules.launch(),
        toll: toll.buffer.buffer_arg(),
    });
    let toll = toll.sums(device);
    let verdicts = device.empty(firms * Verdicts::WORDS);
    let hangings = ScatterGroups::new(device, firms, households);
    host.dispatch::<_, InquestInput>(hold_inquests, each_firm(), |_| InquestInputLaunch {
        rules: rules.launch(),
        toll: toll.buffer_arg(),
        verdicts: VerdictsLaunch::over(&verdicts),
        hangings: hangings.buffer.buffer_arg(),
        firms: firms as u32,
    });
    let hangings = hangings.sums(device);
    host.dispatch::<_, MourningInput>(mourn, each_household(), |_| MourningInputLaunch {
        verdicts: VerdictsLaunch::over(&verdicts),
        hangings: hangings.buffer_arg(),
    });
}

pub fn schedule<C: Hosted>(schedule: &mut Schedule<C>, policy: LaborRelations) {
    schedule
        .stage(
            "labor_relations",
            HostStage::launching(systems(), move |context: &mut C| {
                let world = context.world();
                let day = world.clock.kernel_day()?;
                relate(&world.hosted()?, LaborRules::new(&policy, day));
                Ok(())
            })
            .touching([economy_config(Sharing::Read), control(Sharing::Write)]),
        )
        .within(Phase::Observation, Slot::Close);
}

fn systems() -> SystemSet {
    SystemSet::within(module_path!())
}
