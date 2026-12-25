use super::*;
use bad_econ_core::{
    groups::Split,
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

#[derive(CubeType)]
struct TrackTally {
    units: u32,
    levels: u32,
}

#[cube]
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

#[cube]
fn line_units(tracks: &Tracks, carrier: u32, first: u32, past: u32) -> u32 {
    let mut units = 0u32;
    for ordinal in first..min(past, tracks.laid.count(carrier)) {
        let segment = tracks.segments.at(tracks.laid.nth(carrier, ordinal));
        units += ceildiv(segment.length(), tracks.terms.length_unit);
    }
    units
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum MaterialPlan {
    Construction,
    Maintenance,
}

impl MaterialPlan {
    const fn track_units(self) -> u32 {
        match self {
            Self::Construction => 1,
            Self::Maintenance => MAINTENANCE_TRACK_UNITS,
        }
    }
}

#[cube]
pub(super) fn railway() -> At<EachGood> {
    each_good(good_word(Good::Railway))
}

#[cube]
fn held(actors: &Actors, capacity: &RegionalCapacity) -> ActorRow {
    actors.claim(Unique::<Actor>::assume(capacity.holder()))
}

#[cube]
fn material(tracks: &Tracks, index: u32) -> TrackMaterialView {
    tracks.materials.at(Ref::<TrackMaterial>::new(index))
}

#[cube]
fn quantity(material: &TrackMaterialView, #[comptime] plan: MaterialPlan) -> u32 {
    match comptime!(plan) {
        MaterialPlan::Construction => material.construction(),
        MaterialPlan::Maintenance => material.maintenance(),
    }
}

#[cube]
fn required(material: &TrackMaterialView, units: u32, #[comptime] plan: MaterialPlan) -> Ticks {
    CheckedTicks::ceiling_ratio(
        ticks(units, 0),
        quantity(material, plan),
        comptime!(plan.track_units()),
    )
    .value
}

#[cube]
fn wear(material: &TrackMaterialView, units: u32, phase: u32) -> Ticks {
    let rate = times32(units, material.maintenance());
    minus(
        ratio_fixed(
            rate,
            phase + 1,
            comptime!(MaterialPlan::Maintenance.track_units()),
        )
        .value,
        ratio_fixed(
            rate,
            phase,
            comptime!(MaterialPlan::Maintenance.track_units()),
        )
        .value,
    )
}

#[cube]
fn fuel_reach(terms: &RailTerms, coal: Ticks) -> u32 {
    minimum(
        divide(times(coal, comptime!(FUEL_UNITS)).value, max(terms.fuel, 1)),
        ticks(u32::MAX, 0),
    )
    .extract(LOW_WORD)
}

#[cube]
pub fn fuel_burned(terms: &RailTerms, units: Ticks) -> Ticks {
    CheckedTicks::ceiling_ratio(units, terms.fuel, comptime!(FUEL_UNITS)).value
}

#[cube]
fn supplied(firm: &ActorView, tracks: &Tracks, units: u32, #[comptime] plan: MaterialPlan) -> bool {
    let mut funded = true;
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        funded = funded
            && !lt(
                firm.inventory(each_good(material.good())),
                required(&material, units, plan),
            );
    }
    funded
}

#[cube]
fn upkeep_reach(firm: &ActorView, tracks: &Tracks, units: u32) -> u32 {
    let mut reach = ticks(units, 0);
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        let required = material.maintenance();
        let stocked = ratio(
            firm.inventory(each_good(material.good())),
            comptime!(MaterialPlan::Maintenance.track_units()),
            max(required, 1),
        )
        .value;
        reach = select(required > 0, minimum(reach, stocked), reach);
    }
    reach.extract(LOW_WORD)
}

#[cube]
fn draw(firm: &mut ActorRow, good: u32, amount: Ticks) {
    let stock = firm.inventory(each_good(good));
    use_input(firm, good, stock, amount);
}

#[cube]
fn construct(firm: &mut ActorRow, tracks: &Tracks, units: u32) {
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        let amount = required(&material, units, MaterialPlan::Construction);
        draw(firm, material.good(), amount);
    }
}

#[cube]
fn maintain(firm: &mut ActorRow, tracks: &Tracks, units: u32, phase: u32) {
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        let amount = wear(&material, units, phase);
        draw(firm, material.good(), amount);
    }
}

#[derive(CubeType)]
struct NewLines {
    laid: u32,
    units: u32,
}

#[cube]
impl NewLines {
    fn within(firm: &ActorView, tracks: &Tracks, carrier: u32, crews: u32) -> NewLines {
        let built = firm.rail_built().extract(LOW_WORD);
        let mut lines = NewLines {
            laid: 0u32,
            units: 0u32,
        };
        let mut stocked = true;
        for line in built..min(built + crews, tracks.laid.count(carrier)) {
            let units = lines.units + line_units(tracks, carrier, line, line + 1);
            stocked = stocked && supplied(firm, tracks, units, MaterialPlan::Construction);
            lines.laid += u32::cast_from(stocked);
            lines.units = select(stocked, units, lines.units);
        }
        lines
    }
}

#[derive(CubeType)]
struct TrackWork {
    built: u32,
    upkept: u32,
    maintained: bool,
}

#[cube]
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
        let built = firm.rail_built().extract(LOW_WORD);
        let active = operating(&firm.view());
        let workers = firm.plan().extract(LOW_WORD) - firm.slots().extract(LOW_WORD);
        let day = Workday::of(config, &firm.view());
        let crew = day.days_of(ticks(workers, 0)).extract(LOW_WORD);
        let upkeep_crew = ceildiv(built, comptime!(SEGMENTS_PER_CREW));
        let maintained = active
            && crew >= max(upkeep_crew, 1)
            && supplied(&firm.view(), tracks, tally.units, MaterialPlan::Maintenance);
        let reach = upkeep_reach(&firm.view(), tracks, tally.units + tally.levels);
        let upkept = select(maintained, max(reach, tally.units) - tally.units, 0);
        let mut rail_crews = 0u32;
        let mut laid = 0u32;
        if maintained {
            let phase = (cycle
                + firm.id().row() % comptime!(MaterialPlan::Maintenance.track_units()))
                % comptime!(MaterialPlan::Maintenance.track_units());
            maintain(firm, tracks, tally.units + upkept, phase);
            let builders = min(crew - upkeep_crew, firms);
            let lines = NewLines::within(&firm.view(), tracks, carrier, builders);
            construct(firm, tracks, lines.units);
            laid = lines.laid;
            rail_crews = upkeep_crew + laid;
        }
        firm.set_crew_minutes(ticks(workers * day.shift - rail_crews * day.batch(), 0));
        TrackWork {
            built: built + laid,
            upkept,
            maintained,
        }
    }
}

#[cube]
fn affordable_levels(firm: &ActorView, tracks: &Tracks) -> u32 {
    let mut affordable = ticks(u32::MAX, 0);
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        affordable = minimum(
            affordable,
            divide(
                firm.inventory(each_good(material.good())),
                material.construction(),
            ),
        );
    }
    affordable.extract(LOW_WORD)
}

#[cube]
fn expected_demand(track: &RegionalCapacity, holder: &ActorView) -> Ticks {
    let remembered = track.value(holder, comptime!(RailCapacityField::Demand));
    let offered = track.value(holder, comptime!(RailCapacityField::Offered));
    plus(
        ratio(
            remembered,
            comptime!(DEMAND_MEMORY - 1),
            comptime!(DEMAND_MEMORY),
        )
        .value,
        ratio(offered, 1, comptime!(DEMAND_MEMORY)).value,
    )
    .value
}

#[cube]
fn missing_levels(terms: &RailTerms, level: u32, demand: Ticks, builders: u32) -> u32 {
    let needed = minimum(
        CheckedTicks::ceiling_ratio(demand, 1, terms.units_per_level).value,
        ticks(MAX_TRACK_LEVEL, 0),
    )
    .extract(LOW_WORD);
    select(level > 0, min(max(needed, level) - level, builders), 0)
}

#[cube]
fn laid_level(tracks: &Tracks, region: Ref<RailRegion>, built: u32, standing: u32) -> u32 {
    let laid = u32::cast_from(tracks.regions.at(region).first_segment() < built);
    max(standing, laid)
}

#[cube]
fn levels_missing(
    actors: &Actors,
    tracks: &Tracks,
    carrier: u32,
    built: u32,
    builders: u32,
) -> u32 {
    let mut missing = 0u32;
    for at in 0..tracks.held.count(carrier) {
        let region = tracks.held.nth(carrier, at);
        let track = RegionalCapacity::new(&tracks.terms, region.row());
        let holder = actors.live(track.holder());
        let level = laid_level(tracks, region, built, track.level(&holder));
        let demand = expected_demand(&track, &holder);
        missing += missing_levels(&tracks.terms, level, demand, builders);
    }
    missing
}

#[derive(CubeType)]
struct TrackService {
    built: u32,
    maintained: bool,
    builders: u32,
    upkeep: u32,
    works: Split,
    fuel: u32,
    upgrades: u32,
    capacity: u64,
    operating: u64,
}

#[cube]
impl TrackService {
    fn run(&mut self, actors: &Actors, tracks: &Tracks, carrier: u32) {
        for at in 0..tracks.held.count(carrier) {
            self.serve(actors, tracks, tracks.held.nth(carrier, at));
        }
    }

    fn serve(&mut self, actors: &Actors, tracks: &Tracks, region: Ref<RailRegion>) {
        let terms = &tracks.terms;
        let track = RegionalCapacity::new(terms, region.row());
        let mut holder = held(actors, &track);
        let standing = track.level(&holder.view());
        let level = laid_level(tracks, region, self.built, standing);
        let demand = expected_demand(&track, &holder.view());
        let extra = max(standing, 1) - 1;
        let upkept = min(extra, self.upkeep);
        self.upkeep -= upkept;
        let missing = missing_levels(terms, level, demand, self.builders);
        let upgraded = self.works.next(ticks(missing, 0)).extract(LOW_WORD);
        self.upgrades += upgraded;
        let level = level + upgraded;
        let served = select(level > 0, 1 + upkept + upgraded, 0) * terms.units_per_level;
        let available = min(select(self.maintained, served, 0), self.fuel);
        self.fuel -= available;
        for field in RailCapacityField::ALL {
            let value = match comptime!(field) {
                RailCapacityField::Level => ticks(level, 0),
                RailCapacityField::Available => ticks(available, 0),
                RailCapacityField::Demand => demand,
                RailCapacityField::Offered => zero(),
            };
            track.set(&mut holder, field, value);
        }
        self.capacity += u64::cast_from(level * terms.units_per_level);
        self.operating += u64::cast_from(available);
    }
}

#[cube]
fn operator(actors: &Actors, carrier: &CarrierRow) -> ActorRow {
    actors.claim(Unique::<Actor>::assume(carrier.firm()))
}

#[system(over = Carrier)]
pub(super) fn operate_railways(
    carrier: CarrierRow,
    tracks: Tracks,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    clock: Clock,
) {
    let mut firm = operator(&actors, &carrier);
    let firms = profiles.at(Ref::beside(firm.id())).firms();
    let carrier = carrier.id().row();
    let cycle = clock.day() % comptime!(MaterialPlan::Maintenance.track_units());
    let built = firm.rail_built().extract(LOW_WORD);
    let tally = TrackTally::survey(&actors, &tracks, carrier, built);
    let work = TrackWork::carry_out(&config, &mut firm, firms, &tracks, carrier, &tally, cycle);
    let fuel = fuel_reach(
        &tracks.terms,
        firm.inventory(each_good(good_word(Good::Coal))),
    );
    let budget = affordable_levels(&firm.view(), &tracks);
    firm.set_rail_built(ticks(work.built, 0));
    firm.set_rail_operating(ticks(select(work.maintained, work.built, 0), 0));
    let expired = firm.inventory(railway());
    record_use(&mut firm, expired);
    let builders = select(
        work.maintained && work.upkept == tally.levels,
        expanding_firms(&config, &profiles, &firm.view()),
        0,
    );
    let missing = levels_missing(&actors, &tracks, carrier, work.built, builders);
    let mut service = TrackService {
        built: work.built,
        maintained: work.maintained,
        builders,
        upkeep: work.upkept,
        works: Split::new(ticks(min(budget, missing), 0), ticks(missing, 0)),
        fuel,
        upgrades: 0u32,
        capacity: 0u64,
        operating: 0u64,
    };
    service.run(&actors, &tracks, carrier);
    construct(&mut firm, &tracks, service.upgrades);
    let production = narrowed(service.operating);
    firm.set_rail_capacity(narrowed(service.capacity));
    firm.set_inventory(railway(), production);
    firm.add_produced(production);
    firm.add_unscaled_produced(production);
    firm.set_rail_revenue(ticks(0, 0));
}

#[cube]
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
                let built = firm.rail_built().extract(LOW_WORD);
                let firms = profiles.at(Ref::beside(firm.id())).firms();
                let builders = expanding_firms(config, profiles, firm);
                let mut units = line_units(tracks, carrier, 0, built);
                let mut next = line_units(tracks, carrier, built, built + firms);
                let mut carried = zero();
                for at in 0..tracks.held.count(carrier) {
                    let region = tracks.held.nth(carrier, at).row();
                    let capacity = RegionalCapacity::new(terms, region);
                    let holder = actors.at(capacity.holder());
                    let level = capacity.level(&holder);
                    carried = plus(carried, times32(level, terms.units_per_level)).value;
                    let demand = capacity.value(&holder, comptime!(RailCapacityField::Demand));
                    units += max(level, 1) - 1;
                    next += missing_levels(terms, level, demand, builders);
                }
                for index in 0..tracks.materials.count() {
                    let material = material(tracks, index);
                    if good == material.good() {
                        let construction = required(&material, next, MaterialPlan::Construction);
                        let upkeep = CheckedTicks::ceiling_ratio(
                            times32(units + next, config.coverage + config.ring),
                            material.maintenance(),
                            comptime!(MaterialPlan::Maintenance.track_units()),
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

#[cube]
pub fn record_use(actor: &mut ActorRow, units: Ticks) {
    actor.add_goods_used(each_good(good_word(Good::Railway)), units);
    actor.add_used(units);
}

#[cube]
pub fn crews(networks: &Networks, firm: &ActorView, firms: u32) -> u32 {
    let built = firm.rail_built().extract(LOW_WORD);
    let mut segments = 0;
    #[comptime]
    match networks {
        ComptimeOption::Some(tracks) => {
            for carrier in 0..tracks.carriers.count() {
                if tracks.firm(carrier) == firm.id().row() {
                    segments += tracks.laid.count(carrier);
                }
            }
        }
        ComptimeOption::None => (),
    }
    ceildiv(built, comptime!(SEGMENTS_PER_CREW)) + min(max(segments, built) - built, firms)
}

#[system(over = Carrier)]
pub(super) fn close_railways(carrier: CarrierRow, tracks: Tracks, actors: Actors) {
    let mut firm = operator(&actors, &carrier);
    let carrier = carrier.id().row();
    if firm
        .code::<EnterpriseState>()
        .at_least(EnterpriseState::Liquidating)
    {
        let expired = firm.inventory(railway());
        record_use(&mut firm, expired);
        firm.set_inventory(railway(), ticks(0, 0));
        firm.set_rail_operating(ticks(0, 0));
        for at in 0..tracks.held.count(carrier) {
            let capacity = RegionalCapacity::new(&tracks.terms, tracks.held.nth(carrier, at).row());
            capacity.set(
                &mut held(&actors, &capacity),
                comptime!(RailCapacityField::Available),
                zero(),
            );
        }
    }
}
