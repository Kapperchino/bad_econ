use super::{rail_network::upgrade_wanted, *};
use bad_econ_core::table::{At, narrowed};
use bad_econ_domain::railway::{FUEL_UNITS, MAINTENANCE_TRACK_UNITS, SEGMENTS_PER_CREW};
use bad_econ_world::{
    business::{Workday, expands, operating},
    stock::{each_good, use_input},
    tables::{ActorView, EachGood},
    transport::{
        Networks,
        rail::{TrackMaterial, TrackMaterialView, Tracks},
    },
};

#[derive(CubeType)]
struct TrackTally {
    units: u32,
    levels: u32,
    next: u32,
}

#[cube]
impl TrackTally {
    fn new() -> TrackTally {
        TrackTally {
            units: 0u32,
            levels: 0u32,
            next: 0u32,
        }
    }

    fn survey(actors: &Actors, tracks: &Tracks, carrier: u32, built: u32) -> TrackTally {
        let mut tally = TrackTally::new();
        tally.add_tracks(tracks, carrier, built);
        for at in 0..tracks.held.count(carrier) {
            let capacity = RegionalCapacity::new(&tracks.terms, tracks.held.nth(carrier, at).row());
            tally.add_level(capacity.level(&actors.live(capacity.holder())));
        }
        tally
    }

    fn add_tracks(&mut self, tracks: &Tracks, carrier: u32, built: u32) {
        for at in 0..tracks.laid.count(carrier) {
            let segment = tracks.segments.at(tracks.laid.nth(carrier, at));
            let ordinal = segment.ordinal();
            let length = ceildiv(segment.length(), tracks.terms.length_unit);
            self.units += select(ordinal < built, length, 0);
            self.next += select(ordinal == built, length, 0);
        }
    }

    fn add_level(&mut self, level: u32) {
        self.levels += max(level, 1) - 1;
    }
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
        tracks: &Tracks,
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
        if maintained {
            let phase = (cycle
                + firm.id().row() % comptime!(MaterialPlan::Maintenance.track_units()))
                % comptime!(MaterialPlan::Maintenance.track_units());
            maintain(firm, tracks, tally.units + upkept, phase);
        }
        let build = maintained
            && crew > upkeep_crew
            && tally.next > 0
            && supplied(&firm.view(), tracks, tally.next, MaterialPlan::Construction);
        if build {
            construct(firm, tracks, tally.next);
        }
        let rail_crews = select(maintained, upkeep_crew, 0) + u32::cast_from(build);
        firm.set_crew_minutes(ticks(workers * day.shift - rail_crews * day.batch(), 0));
        TrackWork {
            built: built + u32::cast_from(build),
            upkept,
            maintained,
        }
    }
}

#[cube]
fn affordable_upgrades(firm: &ActorView, tracks: &Tracks) -> u32 {
    let mut affordable = ticks(tracks.regions.count(), 0);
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

#[derive(CubeType)]
struct TrackService {
    built: u32,
    maintained: bool,
    expanding: bool,
    upkeep: u32,
    budget: u32,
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
        let laid = u32::cast_from(tracks.regions.at(region).first_segment() < self.built);
        let level = max(standing, laid);
        let demand = track.value(&holder.view(), comptime!(RailCapacityField::Demand));
        let extra = max(standing, 1) - 1;
        let upkept = min(extra, self.upkeep);
        self.upkeep -= upkept;
        let wanted = u32::cast_from(self.expanding && upgrade_wanted(terms, level, demand));
        let upgraded = min(wanted, self.budget);
        self.budget -= upgraded;
        self.upgrades += upgraded;
        let level = level + upgraded;
        let served = select(level > 0, 1 + upkept + upgraded, 0) * terms.units_per_level;
        let available = min(select(self.maintained, served, 0), self.fuel);
        self.fuel -= available;
        track.set(
            &mut holder,
            comptime!(RailCapacityField::Level),
            ticks(level, 0),
        );
        track.set(
            &mut holder,
            comptime!(RailCapacityField::Available),
            ticks(available, 0),
        );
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
    let carrier = carrier.id().row();
    let cycle = clock.day() % comptime!(MaterialPlan::Maintenance.track_units());
    let built = firm.rail_built().extract(LOW_WORD);
    let tally = TrackTally::survey(&actors, &tracks, carrier, built);
    let work = TrackWork::carry_out(&config, &mut firm, &tracks, &tally, cycle);
    let fuel = fuel_reach(
        &tracks.terms,
        firm.inventory(each_good(good_word(Good::Coal))),
    );
    let budget = affordable_upgrades(&firm.view(), &tracks);
    firm.set_rail_built(ticks(work.built, 0));
    firm.set_rail_operating(ticks(select(work.maintained, work.built, 0), 0));
    let expired = firm.inventory(railway());
    record_use(&mut firm, expired);
    let mut service = TrackService {
        built: work.built,
        maintained: work.maintained,
        expanding: work.maintained
            && work.upkept == tally.levels
            && expands(&config, &profiles, &firm.view()),
        upkeep: work.upkept,
        budget,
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
                let mut tally = TrackTally::new();
                tally.add_tracks(tracks, carrier, built);
                let expanding = expands(config, profiles, firm);
                let mut carried = 0u32;
                for at in 0..tracks.held.count(carrier) {
                    let region = tracks.held.nth(carrier, at).row();
                    let capacity = RegionalCapacity::new(terms, region);
                    let holder = actors.at(capacity.holder());
                    let level = capacity.level(&holder);
                    carried += level * terms.units_per_level;
                    let demand = capacity.value(&holder, comptime!(RailCapacityField::Demand));
                    tally.add_level(level);
                    tally.next += u32::cast_from(expanding && upgrade_wanted(terms, level, demand));
                }
                let units = tally.units + tally.levels;
                let next = tally.next;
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
                let running = fuel_burned(terms, times32(carried, config.coverage + config.ring));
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

#[system(over = RailRegion)]
pub(super) fn record_dormant_demand(region: RowId, terms: RailTerms, actors: Actors) {
    let capacity = RegionalCapacity::new(&terms, region.row);
    let mut holder = held(&actors, &capacity);
    let units = times32(capacity.level(&holder.view()), terms.units_per_level);
    let available = capacity.value(&holder.view(), comptime!(RailCapacityField::Available));
    let demand = capacity.value(&holder.view(), comptime!(RailCapacityField::Demand));
    capacity.set(
        &mut holder,
        comptime!(RailCapacityField::Demand),
        maximum(demand, minus(units, available)),
    );
}

#[cube]
pub fn record_use(actor: &mut ActorRow, units: Ticks) {
    actor.add_goods_used(each_good(good_word(Good::Railway)), units);
    actor.add_used(units);
}

#[cube]
pub fn crews(networks: &Networks, firm: &ActorView) -> u32 {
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
    ceildiv(built, comptime!(SEGMENTS_PER_CREW)) + u32::cast_from(segments > built)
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
