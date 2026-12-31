use super::*;
use bad_econ_core::{
    model::query::Allocation,
    table::{At, narrowed},
};
use bad_econ_domain::railway::{
    FUEL_UNITS, MAINTENANCE_TRACK_UNITS, MAX_TRACK_LEVEL, SEGMENTS_PER_CREW,
};
use bad_econ_world::{
    business::{Workday, expanding_firms, operating},
    stock::{each_good, use_input},
    tables::{ActorView, EachGood},
    transport::{
        Networks,
        rail::{TrackMaterial, TrackMaterialView, Tracks},
    },
};

const DEMAND_MEMORY: u32 = 4;

#[value]
struct TrackTally {
    units: u32,
    levels: u32,
}

#[calculation]
impl TrackTally {
    fn survey(actors: &Actors, tracks: &Tracks, carrier: u32, built: u32) -> TrackTally {
        let mut tally = TrackTally {
            units: line_units(tracks, carrier, 0, built),
            levels: 0u32,
        };
        for at in 0..tracks.held.count(carrier) {
            let capacity = RegionalCapacity::new(&tracks.terms, tracks.held.nth(carrier, at).row());
            tally.add_level(capacity.level(&actors.live(capacity.holder())));
        }
        tally
    }

    fn add_level(&mut self, level: u32) {
        self.levels += max(level, 1) - 1;
    }
}

#[calculation]
fn line_units(tracks: &Tracks, carrier: u32, first: u32, past: u32) -> u32 {
    let mut units = 0u32;
    for ordinal in first..min(past, tracks.laid.count(carrier)) {
        let segment = tracks.segments.at(tracks.laid.nth(carrier, ordinal));
        units += ceildiv(segment.length(), tracks.terms.length_unit);
    }
    units
}

#[calculation]
pub(super) fn railway() -> At<EachGood> {
    each_good(good_word(Good::Railway))
}

#[calculation]
fn held(actors: &Actors, capacity: &RegionalCapacity) -> ActorRow {
    actors.edit(capacity.holder())
}

#[calculation]
fn material(tracks: &Tracks, index: u32) -> TrackMaterialView {
    tracks.materials.at(Ref::<TrackMaterial>::new(index))
}

#[calculation]
fn wear(material: &TrackMaterialView, units: u32, phase: u32) -> Ticks {
    let rate = times32(units, material.maintenance);
    minus(
        ratio_fixed(rate, phase + 1, const { MAINTENANCE_TRACK_UNITS }).value,
        ratio_fixed(rate, phase, const { MAINTENANCE_TRACK_UNITS }).value,
    )
}

#[calculation]
fn fuel_reach(terms: &RailTerms, coal: Ticks, capacity: Ticks) -> Ticks {
    let stocked = minimum(fuel_burned(terms, capacity), coal);
    minimum(
        capacity,
        ratio(stocked, const { FUEL_UNITS }, max(terms.fuel, 1)).value,
    )
}

#[calculation]
pub fn fuel_burned(terms: &RailTerms, units: Ticks) -> Ticks {
    CheckedTicks::ceiling_ratio(units, terms.fuel, const { FUEL_UNITS }).value
}

#[calculation]
fn maintains(firm: &ActorView, tracks: &Tracks, units: u32, phase: u32) -> bool {
    let mut funded = true;
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        funded = funded
            && !lt(
                firm.inventory[each_good(material.good())],
                wear(&material, units, phase),
            );
    }
    funded
}

#[calculation]
fn upkeep_reach(firm: &ActorView, tracks: &Tracks, units: u32) -> u32 {
    let mut reach = ticks(units, 0);
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        let required = material.maintenance();
        let stocked = ratio(
            firm.inventory[each_good(material.good())],
            const { MAINTENANCE_TRACK_UNITS },
            max(required, 1),
        )
        .value;
        reach = select(required > 0, minimum(reach, stocked), reach);
    }
    reach.extract(LOW_WORD)
}

#[calculation]
fn draw(firm: &mut ActorRow, good: u32, amount: Ticks) {
    use_input(firm, good, amount);
}

#[calculation]
fn construct(firm: &mut ActorRow, tracks: &Tracks, units: u32) {
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        let amount = times32(units, material.construction());
        draw(firm, material.good(), amount);
    }
}

#[calculation]
fn maintain(firm: &mut ActorRow, tracks: &Tracks, units: u32, phase: u32) {
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        let amount = wear(&material, units, phase);
        draw(firm, material.good(), amount);
    }
}

#[calculation]
fn progress(firm: &ActorView) -> u32 {
    divide(
        firm.batch_work,
        max(bad_econ_world::business::batch_labor(firm), 1),
    )
    .extract(LOW_WORD)
}

#[value]
struct NewLines {
    laid: u32,
    units: u32,
    partial: u32,
}

#[calculation]
impl NewLines {
    fn within(firm: &ActorView, tracks: &Tracks, carrier: u32, crews: u32) -> NewLines {
        let built = firm.rail_built.extract(LOW_WORD);
        let prior = progress(firm);
        let available = min(affordable_levels(firm, tracks), crews);
        let mut laid = 0u32;
        let mut units = 0u32;
        let mut progress = prior;
        while units < available && built + laid < tracks.laid.count(carrier) {
            let line = built + laid;
            let length = line_units(tracks, carrier, line, line + 1);
            progress = min(progress, length);
            let worked = min(available - units, length - progress);
            progress += worked;
            units += worked;
            laid += (progress == length) as u32;
            progress = select(progress == length, 0, progress);
        }
        NewLines {
            laid,
            units,
            partial: progress,
        }
    }
}

#[value]
struct TrackWork {
    built: u32,
    upkept: u32,
    builders: u32,
    maintained: bool,
}

#[calculation]
impl TrackWork {
    fn carry_out(
        config: &EconomyConfig,
        firm: &mut ActorRow,
        firms: u32,
        tracks: &Tracks,
        carrier: u32,
        tally: &TrackTally,
        cycle: u32,
    ) -> TrackWork {
        let built = firm.rail_built.extract(LOW_WORD);
        let active = operating(&firm.view());
        let workers = firm.plan.extract(LOW_WORD) - firm.slots.extract(LOW_WORD);
        let day = Workday::of(config, &firm.view());
        let crew = divide(times32(workers, day.shift), max(day.batch(), 1)).extract(LOW_WORD);
        let upkeep_crew = ceildiv(built, const { SEGMENTS_PER_CREW });
        let total = tally.units + tally.levels;
        let full = maintains(&firm.view(), tracks, total, cycle);
        let reach = select(full, total, upkeep_reach(&firm.view(), tracks, total));
        let maintained = active
            && crew >= max(upkeep_crew, 1)
            && (reach >= tally.units || maintains(&firm.view(), tracks, tally.units, cycle));
        let upkept = select(maintained, max(reach, tally.units) - tally.units, 0);
        let mut rail_crews = 0u32;
        let mut laid = 0u32;
        let mut worked = 0u32;
        if maintained {
            maintain(firm, tracks, tally.units + upkept, cycle);
            let builders = min(crew - upkeep_crew, firms);
            let lines = NewLines::within(&firm.view(), tracks, carrier, builders);
            construct(firm, tracks, lines.units);
            laid = lines.laid;
            worked = lines.units;
            firm.batch_work = times32(lines.partial, day.batch());
            rail_crews = upkeep_crew + worked;
        }
        firm.crew_minutes = minus(
            times32(workers, day.shift),
            times32(rail_crews, day.batch()),
        );
        TrackWork {
            built: built + laid,
            builders: min(firms - worked, crew - rail_crews),
            upkept,
            maintained,
        }
    }
}

#[calculation]
fn affordable_levels(firm: &ActorView, tracks: &Tracks) -> u32 {
    let mut affordable = ticks(u32::MAX, 0);
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        let cost = material.construction();
        if cost > 0 {
            affordable = minimum(
                affordable,
                divide(firm.inventory[each_good(material.good())], cost),
            );
        }
    }
    affordable.extract(LOW_WORD)
}

#[calculation]
fn demand_signal(terms: &RailTerms, track: &RegionalCapacity, holder: &ActorView) -> Ticks {
    let remembered = track.value(holder, const { RailCapacityField::Demand });
    let offered = track.value(holder, const { RailCapacityField::Offered });
    let unused = track.value(holder, const { RailCapacityField::Available });
    let service = scheduled(terms, track.level(holder), remembered);
    let booked = positive(service, unused);
    select(equal(unused, zero()), offered, minimum(offered, booked))
}

#[calculation]
fn expected_demand(terms: &RailTerms, track: &RegionalCapacity, holder: &ActorView) -> Ticks {
    let remembered = track.value(holder, const { RailCapacityField::Demand });
    let demand = demand_signal(terms, track, holder);
    plus(
        ratio(
            remembered,
            const { DEMAND_MEMORY - 1 },
            const { DEMAND_MEMORY },
        )
        .value,
        ratio(demand, 1, const { DEMAND_MEMORY }).value,
    )
    .value
}

#[calculation]
fn missing_levels(terms: &RailTerms, level: u32, demand: Ticks, builders: u32) -> u32 {
    let needed = minimum(
        CheckedTicks::ceiling_ratio(demand, 1, terms.units_per_level).value,
        ticks(MAX_TRACK_LEVEL, 0),
    )
    .extract(LOW_WORD);
    select(level > 0, min(max(needed, level) - level, builders), 0)
}

#[calculation]
fn laid_level(tracks: &Tracks, region: Ref<RailRegion>, built: u32, standing: u32) -> u32 {
    let laid = (tracks.regions.at(region).first_segment() < built) as u32;
    max(standing, laid)
}

#[calculation]
fn pending_units(firm: &ActorView, tracks: &Tracks, carrier: u32, built: u32, firms: u32) -> u32 {
    let length = line_units(tracks, carrier, built, built + firms);
    length - min(length, progress(firm))
}

#[calculation]
fn scheduled(terms: &RailTerms, level: u32, demand: Ticks) -> Ticks {
    let capacity = times32(level, terms.units_per_level);
    let wagon = const { bad_econ_domain::Vehicle::Wagon.payload_kilograms() };
    minimum(
        capacity,
        plus(minimum(demand, capacity), ticks(wagon, 0)).value,
    )
}

#[value]
struct Expansion {
    scheduled: Ticks,
    missing: u32,
}

#[calculation]
impl Expansion {
    fn survey(
        actors: &Actors,
        tracks: &Tracks,
        carrier: u32,
        built: u32,
        builders: u32,
    ) -> Expansion {
        let mut plan = Expansion {
            scheduled: zero(),
            missing: 0u32,
        };
        for at in 0..tracks.held.count(carrier) {
            let region = tracks.held.nth(carrier, at);
            let track = RegionalCapacity::new(&tracks.terms, region.row());
            let holder = actors.live(track.holder());
            let level = laid_level(tracks, region, built, track.level(&holder));
            let demand = expected_demand(&tracks.terms, &track, &holder);
            plan.scheduled = plus(plan.scheduled, scheduled(&tracks.terms, level, demand)).value;
            plan.missing += missing_levels(&tracks.terms, level, demand, builders);
        }
        plan
    }
}

#[value]
struct TrackService {
    built: u32,
    maintained: bool,
    builders: u32,
    upkeep: u32,
    works: Allocation,
    capacity: u64,
    operating: u64,
}

#[calculation]
impl TrackService {
    fn run(&mut self, actors: &Actors, tracks: &Tracks, carrier: u32) {
        for at in 0..tracks.held.count(carrier) {
            self.serve(actors, tracks, tracks.held.nth(carrier, at));
        }
    }

    fn fueled(&self, actors: &Actors, tracks: &Tracks, carrier: u32, coal: Ticks) -> Ticks {
        let planned = narrowed(self.operating);
        let supplied = fuel_reach(&tracks.terms, coal, planned);
        if lt(supplied, planned) {
            (0u32..tracks.held.count(carrier))
                .allocate(native(supplied), native(planned), |at| {
                    let region = tracks.held.nth(carrier, at);
                    let track = RegionalCapacity::new(&tracks.terms, region.row());
                    let holder = actors.live(track.holder());
                    native(track.value(&holder, const { RailCapacityField::Available }))
                })
                .for_each(|at, amount| {
                    let region = tracks.held.nth(carrier, at);
                    let track = RegionalCapacity::new(&tracks.terms, region.row());
                    let mut holder = held(actors, &track);
                    track.set(
                        &mut holder,
                        const { RailCapacityField::Available },
                        narrowed(amount),
                    );
                });
        }
        supplied
    }

    fn serve(&mut self, actors: &Actors, tracks: &Tracks, region: Ref<RailRegion>) {
        let terms = &tracks.terms;
        let track = RegionalCapacity::new(terms, region.row());
        let mut holder = held(actors, &track);
        let standing = track.level(&holder.view());
        let level = laid_level(tracks, region, self.built, standing);
        let demand = expected_demand(terms, &track, &holder.view());
        let extra = max(standing, 1) - 1;
        let upkept = min(extra, self.upkeep);
        self.upkeep -= upkept;
        let missing = missing_levels(terms, level, demand, self.builders);
        let upgraded = self.works.share(missing as u64) as u32;
        let level = level + upgraded;
        let served = select(self.maintained && level > 0, 1 + upkept + upgraded, 0);
        let available = scheduled(terms, served, demand);
        for field in RailCapacityField::ALL {
            let value = match const { field } {
                RailCapacityField::Level => ticks(level, 0),
                RailCapacityField::Available => available,
                RailCapacityField::Demand => demand,
                RailCapacityField::Offered => zero(),
            };
            track.set(&mut holder, field, value);
        }
        self.capacity += (level * terms.units_per_level) as u64;
        self.operating += native(available);
    }
}

#[calculation]
fn operator(actors: &Actors, carrier: &CarrierRow) -> ActorRow {
    actors.edit(carrier.firm)
}

#[bad_econ_core::model]
pub(super) fn operate_railways(
    carrier: &Carrier,
    tracks: Tracks,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    clock: Clock,
) {
    let mut firm = operator(&actors, &carrier);
    let profile = profiles.at(Ref::beside(firm.id()));
    let firms = profile.firms();
    let carrier = carrier.id().row();
    let period = const { MAINTENANCE_TRACK_UNITS };
    let cycle = (clock.day() % period + profile.sequence() % period) % period;
    let built = firm.rail_built().extract(LOW_WORD);
    let tally = TrackTally::survey(&actors, &tracks, carrier, built);
    let work = TrackWork::carry_out(&config, &mut firm, firms, &tracks, carrier, &tally, cycle);
    let budget = affordable_levels(&firm.view(), &tracks);
    firm.set_rail_built(ticks(work.built, 0));
    firm.set_rail_operating(ticks(select(work.maintained, work.built, 0), 0));
    let builders = select(
        work.maintained && work.upkept == tally.levels,
        min(
            work.builders,
            expanding_firms(&config, &profiles, &firm.view()),
        ),
        0,
    );
    let plan = Expansion::survey(&actors, &tracks, carrier, work.built, builders);
    let upgrades = min(min(budget, builders), plan.missing);
    let day = Workday::of(&config, &firm.view());
    firm.set_crew_minutes(minus(firm.crew_minutes(), times32(upgrades, day.batch())));
    construct(&mut firm, &tracks, upgrades);
    let mut service = TrackService {
        built: work.built,
        maintained: work.maintained,
        builders,
        upkeep: work.upkept,
        works: Allocation::new(upgrades as u64, plan.missing as u64),
        capacity: 0u64,
        operating: 0u64,
    };
    service.run(&actors, &tracks, carrier);
    let scheduled = service.fueled(
        &actors,
        &tracks,
        carrier,
        firm.inventory(each_good(good_word(Good::Coal))),
    );
    firm.set_rail_capacity(narrowed(service.capacity));
    bad_econ_world::stock::open_service(&mut firm, railway(), scheduled);
    firm.set_rail_revenue(ticks(0, 0));
}

#[calculation]
pub fn demand(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    tracks: &Tracks,
    firm: &ActorView,
    good: u32,
) -> Ticks {
    let terms = &tracks.terms;
    let mut wanted = zero();
    let requested_material = good == good_word(Good::Coal)
        || good == good_word(Good::Steel)
        || good == good_word(Good::Locomotives);
    if requested_material
        && profiles
            .at(Ref::beside(firm.id()))
            .kind()
            .produces(Good::Railway)
    {
        for carrier in 0..tracks.carriers.count() {
            if tracks.firm(carrier) == firm.id().row() {
                let built = firm.rail_built.extract(LOW_WORD);
                let firms = profiles.at(Ref::beside(firm.id())).firms();
                let pending = pending_units(firm, tracks, carrier, built, firms);
                let lines = min(firms, pending);
                let builders = min(firms - lines, expanding_firms(config, profiles, firm));
                let plan = Expansion::survey(actors, tracks, carrier, built, builders);
                let upgrades = min(builders, plan.missing);
                let tally = TrackTally::survey(actors, tracks, carrier, built);
                let units = tally.units + tally.levels;
                let next = pending + upgrades;
                let carried = plan.scheduled;
                for index in 0..tracks.materials.count() {
                    let material = material(tracks, index);
                    if good == material.good() {
                        let construction = times32(next, material.construction());
                        let upkeep = CheckedTicks::ceiling_ratio(
                            times32(units + next, config.coverage + config.ring),
                            material.maintenance(),
                            const { MAINTENANCE_TRACK_UNITS },
                        )
                        .value;
                        wanted = plus(construction, upkeep).value;
                    }
                }
                let running =
                    fuel_burned(terms, times(carried, config.coverage + config.ring).value);
                wanted = select(
                    good == good_word(Good::Coal),
                    plus(wanted, running).value,
                    wanted,
                );
            }
        }
    }
    wanted
}

#[calculation]
pub fn record_use(actor: &mut ActorRow, units: Ticks) {
    let service = bad_econ_world::stock::RailService {
        good: railway(),
        units,
    };
    service.use_service(actor);
}

#[calculation]
pub fn crews(
    networks: &Networks,
    actors: &Actors,
    firm: &ActorView,
    firms: u32,
    expanding: u32,
) -> u32 {
    let built = firm.rail_built.extract(LOW_WORD);
    let mut crews = ceildiv(built, const { SEGMENTS_PER_CREW });
    match networks {
        Some(tracks) => {
            for carrier in 0..tracks.carriers.count() {
                if tracks.firm(carrier) == firm.id().row() {
                    let pending = pending_units(firm, tracks, carrier, built, firms);
                    let lines = min(firms, pending);
                    let builders = min(firms - lines, expanding);
                    let plan = Expansion::survey(actors, tracks, carrier, built, builders);
                    crews += lines + min(plan.missing, builders);
                }
            }
        }
        None => (),
    }
    crews
}

#[bad_econ_core::model]
pub(super) fn close_railways(carrier: &Carrier, tracks: Tracks, actors: Actors) {
    let mut firm = operator(&actors, &carrier);
    let carrier = carrier.id().row();
    let idle = firm.inventory(railway());
    firm.set_finished_today(plus(firm.sales(), idle).value);
    bad_econ_world::stock::cancel_service(&mut firm, railway());
    for at in 0..tracks.held.count(carrier) {
        let track = RegionalCapacity::new(&tracks.terms, tracks.held.nth(carrier, at).row());
        let mut holder = held(&actors, &track);
        let signal = demand_signal(&tracks.terms, &track, &holder.view());
        track.set(&mut holder, const { RailCapacityField::Offered }, signal);
        track.set(&mut holder, const { RailCapacityField::Available }, zero());
    }
    if firm
        .code::<EnterpriseState>()
        .at_least(EnterpriseState::Liquidating)
    {
        firm.set_rail_operating(ticks(0, 0));
    }
}
