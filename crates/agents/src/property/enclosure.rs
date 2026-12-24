use super::{ConsolidationState, consolidation_status, discard_grain, landholder};
use crate::*;
use anyhow::Result;
use bad_econ_core::{
    list::{List, Listing, Packed},
    record,
    schedule::{HostStage, Schedule},
    system,
    system::Group,
    table::{Reading, Ref},
};
use bad_econ_domain::{Economy, Scenario, enterprise::HouseholdProduction};
use bad_econ_world::{
    host::Control,
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, ActorRow, Actors, GrainFarm, GrainFarmRow, Nation},
    world::World,
};

#[record]
pub struct Expansion {
    farm: u32,
    plots: u32,
}

#[record]
pub struct Holding {
    household: u32,
    x: u32,
    y: u32,
}

struct Expansions;
struct Holdings;

impl List for Expansions {
    type Row = Expansion;
}

impl List for Holdings {
    type Row = Holding;
}

pub fn schedule_consolidation<C: Hosted>(schedule: &mut Schedule<C>, scenario: &Scenario) {
    let config = scenario.config();
    if let (None, Economy::Industrial, HouseholdProduction::Available { .. }) = (
        &config.property,
        config.economy,
        &config.household_production,
    ) {
        schedule
            .stage(
                "consolidate_farms",
                HostStage::open(|context: &mut C| consolidate(context.economy())),
            )
            .within(Phase::AccountsDecisions, Slot::Main);
    }
}

fn consolidate(world: &World) -> Result<()> {
    world
        .play()
        .run(list_expansions)
        .run(list_holdings)
        .pack::<Expansions>()
        .pack::<Holdings>()
        .run(consolidate_farms);
    Ok(())
}

#[system(over = GrainFarm)]
fn list_expansions(
    farm: GrainFarmRow,
    config: EconomyConfig,
    actors: Actors,
    mut control: Control,
    mut expansions: Listing<Expansions>,
) {
    let site = actors.at(farm.view().actor());
    let required = site.pending_capacity().extract(LOW_WORD);
    let ready = consolidation_status(&config, &site).is(ConsolidationState::Ready);
    if ready && required > 0 {
        let replacement = divide_up(
            times32(required, site.output_ticks().extract(LOW_WORD) * 365),
            config.home.annual_yield_per_plot,
            &mut control.words,
        );
        expansions.list(Expansion {
            farm: site.id().row(),
            plots: replacement.extract(LOW_WORD),
        });
    }
}

#[system(over = Actor)]
fn list_holdings(site: ActorRow, profiles: Profiles<Reading>, mut holdings: Listing<Holdings>) {
    let profile = profiles.at(Ref::beside(site.id()));
    let plots = site.land_plots().extract(LOW_WORD);
    if profile.kind().is_household() && plots > 0 {
        let place = profile.location();
        holdings.list(Holding {
            household: site.id().row(),
            x: place.x,
            y: place.y,
        });
    }
}

#[derive(CubeType)]
struct Offer {
    household: u32,
    plots: u64,
    trip: u32,
}

#[derive(CubeType)]
struct Survey {
    actors: Actors,
    holdings: Packed<Holdings>,
    first: u32,
    past: u32,
}

#[cube]
impl Survey {
    fn offer(&self, farm: &Location, at: u32) -> Offer {
        let holding = self.holdings.at(at);
        let held = self.actors.live(Ref::<Actor>::new(holding.household));
        Offer {
            household: holding.household,
            plots: u64::cast_from(held.land_plots().extract(LOW_WORD)),
            trip: farm.distance(&Location::new(holding.x, holding.y)),
        }
    }

    fn plots_within(&self, farm: &Location, radius: u32) -> u64 {
        let mut plots = u64::new(0);
        for at in self.first..self.past {
            let offer = self.offer(farm, at);
            plots += select(offer.trip <= radius, offer.plots, u64::new(0));
        }
        plots
    }

    fn plots_at(&self, farm: &Location, radius: u32) -> u64 {
        let mut plots = u64::new(0);
        for at in self.first..self.past {
            let offer = self.offer(farm, at);
            plots += select(offer.trip == radius, offer.plots, u64::new(0));
        }
        plots
    }

    fn radius(&self, farm: &Location, reach: u32, required: u64, group: &Group) -> u32 {
        let mut low = 0u32;
        let mut high = reach;
        while low < high {
            let middle = low + (high - low) / 2;
            let short = group.sum64(self.plots_within(farm, middle)) < required;
            low = select(short, middle + 1, low);
            high = select(short, high, middle);
        }
        low
    }

    fn take(&self, farm: &Location, radius: u32, required: u64, group: &Group) -> u64 {
        let within = self.plots_within(farm, radius);
        let edge = self.plots_at(farm, radius);
        let mut reached = group.sum64(within - edge) + group.before64(edge);
        let mut taken = u64::new(0);
        for at in self.first..self.past {
            let offer = self.offer(farm, at);
            let nearer = offer.trip < radius;
            let last = offer.trip == radius && reached < required;
            if offer.plots > u64::new(0) && (nearer || last) {
                self.vacate(offer.household);
                taken += offer.plots;
                reached += select(last, offer.plots, u64::new(0));
            }
        }
        group.sum64(taken)
    }

    fn vacate(&self, household: u32) {
        let mut holder = landholder(&self.actors, household);
        holder.add_displaced_plots(holder.land_plots());
        holder.set_land_plots(zero());
        holder.set_crop_work(zero());
        discard_grain(&mut holder);
    }
}

#[system(over = Nation, lanes = Workgroup)]
fn consolidate_farms(
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    expansions: Packed<Expansions>,
    holdings: Packed<Holdings>,
    group: Group,
) {
    let share = ceildiv(holdings.count(), group.width());
    let first = min(group.lane() * share, holdings.count());
    let survey = Survey {
        past: min(first + share, holdings.count()),
        actors,
        holdings,
        first,
    };
    for turn in 0..expansions.count() {
        let expansion = expansions.at(turn);
        if expansion.plots > 0 {
            let farm = profiles.at(Ref::new(expansion.farm)).location();
            let required = u64::cast_from(expansion.plots);
            let radius = survey.radius(&farm, config.search_radius, required, &group);
            let taken = survey.take(&farm, radius, required, &group);
            group.settle();
            if group.leader() {
                landholder(&survey.actors, expansion.farm)
                    .add_occupied_plots(ticks(u32::cast_from(taken), u32::cast_from(taken >> 32)));
            }
            group.settle();
        }
    }
}
