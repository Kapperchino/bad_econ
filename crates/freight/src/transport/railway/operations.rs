use super::{rail_network::upgrade_wanted, *};
use bad_econ_core::table::{Ref, narrowed};
use bad_econ_domain::railway::FUEL_UNITS;
use bad_econ_world::{
    firms::Workday,
    transport::rail::{TrackMaterial, TrackMaterialView, Tracks},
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

    fn survey(ledger: &Ledger<'_>, tracks: &Tracks, carrier: u32, built: u32) -> TrackTally {
        let mut tally = TrackTally::new();
        tally.add_tracks(tracks, carrier, built);
        for at in 0..tracks.held.count(carrier) {
            let region = tracks.held.nth(carrier, at).row();
            tally.add_level(RegionalCapacity::new(&tracks.terms, region).level(ledger));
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
            Self::Maintenance => bad_econ_domain::railway::MAINTENANCE_TRACK_UNITS,
        }
    }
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
fn supplied(
    ledger: &Ledger<'_>,
    tracks: &Tracks,
    firm: u32,
    units: u32,
    #[comptime] plan: MaterialPlan,
) -> bool {
    let mut funded = true;
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        funded = funded
            && !lt(
                ledger.good_value(GoodAccount::Inventory, material.good(), firm),
                required(&material, units, plan),
            );
    }
    funded
}

#[cube]
fn upkeep_reach(ledger: &Ledger<'_>, tracks: &Tracks, firm: u32, units: u32) -> u32 {
    let mut reach = ticks(units, 0);
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        let required = material.maintenance();
        let stocked = ratio(
            ledger.good_value(GoodAccount::Inventory, material.good(), firm),
            comptime!(MaterialPlan::Maintenance.track_units()),
            max(required, 1),
        )
        .value;
        reach = select(required > 0, minimum(reach, stocked), reach);
    }
    reach.extract(LOW_WORD)
}

#[cube]
fn draw(ledger: &mut Ledger<'_>, control: &mut [u32], firm: u32, good: u32, amount: Ticks) {
    let stock = ledger.good_value(GoodAccount::Inventory, good, firm);
    ledger.use_input(control, good, firm, stock, amount);
}

#[cube]
fn construct(ledger: &mut Ledger<'_>, tracks: &Tracks, control: &mut [u32], firm: u32, units: u32) {
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        let amount = required(&material, units, MaterialPlan::Construction);
        draw(ledger, control, firm, material.good(), amount);
    }
}

#[cube]
fn maintain(
    ledger: &mut Ledger<'_>,
    tracks: &Tracks,
    control: &mut [u32],
    firm: u32,
    units: u32,
    phase: u32,
) {
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        let amount = wear(&material, units, phase);
        draw(ledger, control, firm, material.good(), amount);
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
        economy: &mut EconomyView<'_>,
        tracks: &Tracks,
        control: &mut [u32],
        firm: u32,
        tally: &TrackTally,
        cycle: u32,
    ) -> TrackWork {
        let built = economy.ledger.number(Field::RailBuilt, firm);
        let active = economy
            .ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating);
        let workers =
            economy.ledger.number(Field::Plan, firm) - economy.ledger.number(Field::Slots, firm);
        let day = Workday::of(&economy.ledger, firm);
        let crew = day.days_of(ticks(workers, 0)).extract(LOW_WORD);
        let upkeep_crew = ceildiv(
            built,
            comptime!(bad_econ_domain::railway::SEGMENTS_PER_CREW),
        );
        let maintained = active
            && crew >= max(upkeep_crew, 1)
            && supplied(
                &economy.ledger,
                tracks,
                firm,
                tally.units,
                MaterialPlan::Maintenance,
            );
        let reach = upkeep_reach(&economy.ledger, tracks, firm, tally.units + tally.levels);
        let upkept = select(maintained, max(reach, tally.units) - tally.units, 0);
        if maintained {
            maintain(
                &mut economy.ledger,
                tracks,
                control,
                firm,
                tally.units + upkept,
                (cycle + firm % comptime!(MaterialPlan::Maintenance.track_units()))
                    % comptime!(MaterialPlan::Maintenance.track_units()),
            );
        }
        let build = maintained
            && crew > upkeep_crew
            && tally.next > 0
            && supplied(
                &economy.ledger,
                tracks,
                firm,
                tally.next,
                MaterialPlan::Construction,
            );
        if build {
            construct(&mut economy.ledger, tracks, control, firm, tally.next);
        }
        let rail_crews = select(maintained, upkeep_crew, 0) + u32::cast_from(build);
        economy.ledger.set_number(
            Field::CrewMinutes,
            firm,
            workers * day.shift - rail_crews * day.batch(),
        );
        TrackWork {
            built: built + u32::cast_from(build),
            upkept,
            maintained,
        }
    }
}

#[cube]
fn affordable_upgrades(ledger: &Ledger<'_>, tracks: &Tracks, firm: u32) -> u32 {
    let mut affordable = ticks(tracks.regions.count(), 0);
    for index in 0..tracks.materials.count() {
        let material = material(tracks, index);
        affordable = minimum(
            affordable,
            divide(
                ledger.good_value(GoodAccount::Inventory, material.good(), firm),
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
    fn run(&mut self, ledger: &mut Ledger<'_>, tracks: &Tracks, carrier: u32) {
        for at in 0..tracks.held.count(carrier) {
            self.serve(ledger, tracks, tracks.held.nth(carrier, at));
        }
    }

    fn serve(&mut self, ledger: &mut Ledger<'_>, tracks: &Tracks, region: Ref<RailRegion>) {
        let terms = &tracks.terms;
        let track = RegionalCapacity::new(terms, region.row());
        let standing = track.level(&*ledger);
        let laid = u32::cast_from(tracks.regions.at(region).first_segment() < self.built);
        let level = max(standing, laid);
        let demand = track.value(&*ledger, comptime!(RailCapacityField::Demand));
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
        track.set(ledger, comptime!(RailCapacityField::Level), ticks(level, 0));
        track.set(
            ledger,
            comptime!(RailCapacityField::Available),
            ticks(available, 0),
        );
        self.capacity += u64::cast_from(level * terms.units_per_level);
        self.operating += u64::cast_from(available);
    }
}

#[cube]
pub fn infrastructure(
    economy: &mut EconomyView<'_>,
    tracks: &Tracks,
    control: &mut [u32],
    carrier: u32,
    cycle: u32,
) {
    let firm = tracks.firm(carrier);
    let built = economy.ledger.number(Field::RailBuilt, firm);
    let tally = TrackTally::survey(&economy.ledger, tracks, carrier, built);
    let work = TrackWork::carry_out(economy, tracks, control, firm, &tally, cycle);
    let fuel = fuel_reach(
        &tracks.terms,
        economy
            .ledger
            .good_value(GoodAccount::Inventory, good_word(Good::Coal), firm),
    );
    let budget = affordable_upgrades(&economy.ledger, tracks, firm);
    economy
        .ledger
        .set_number(Field::RailBuilt, firm, work.built);
    economy.ledger.set_number(
        Field::RailOperating,
        firm,
        select(work.maintained, work.built, 0),
    );
    let expired = economy.ledger.value(Field::Railway, firm);
    record_use(&mut economy.ledger, control, firm, expired);
    let mut service = TrackService {
        built: work.built,
        maintained: work.maintained,
        expanding: work.maintained
            && work.upkept == tally.levels
            && crate::firms::expands(&*economy, firm),
        upkeep: work.upkept,
        budget,
        fuel,
        upgrades: 0u32,
        capacity: 0u64,
        operating: 0u64,
    };
    service.run(&mut economy.ledger, tracks, carrier);
    construct(&mut economy.ledger, tracks, control, firm, service.upgrades);
    let production = narrowed(service.operating);
    economy
        .ledger
        .set(Field::RailCapacity, firm, narrowed(service.capacity));
    economy.ledger.set(Field::Railway, firm, production);
    economy
        .ledger
        .increase(control, Field::Produced, firm, production);
    economy
        .ledger
        .increase(control, Field::UnscaledProduced, firm, production);
    economy.ledger.set_number(Field::RailRevenue, firm, 0);
}

#[cube]
pub fn demand(economy: &EconomyView<'_>, tracks: &Tracks, firm: u32, good: u32) -> Ticks {
    let config = economy.ledger.config;
    let terms = &tracks.terms;
    let mut wanted = zero();
    let requested_material = good == good_word(Good::Coal)
        || good == good_word(Good::Steel)
        || good == good_word(Good::Locomotives);
    if requested_material
        && economy
            .profiles
            .at(Ref::new(firm))
            .kind()
            .produces(Good::Railway)
    {
        for carrier in 0..tracks.carriers.count() {
            if tracks.firm(carrier) == firm {
                let built = economy.ledger.number(Field::RailBuilt, firm);
                let mut tally = TrackTally::new();
                tally.add_tracks(tracks, carrier, built);
                let expanding = crate::firms::expands(economy, firm);
                let mut carried = 0u32;
                for at in 0..tracks.held.count(carrier) {
                    let region = tracks.held.nth(carrier, at).row();
                    let capacity = RegionalCapacity::new(terms, region);
                    let level = capacity.level(&economy.ledger);
                    carried += level * terms.units_per_level;
                    let demand =
                        capacity.value(&economy.ledger, comptime!(RailCapacityField::Demand));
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

#[cube]
pub fn dormant_demand(ledger: &mut Ledger<'_>, terms: &RailTerms, region: u32) {
    let capacity = RegionalCapacity::new(terms, region);
    let units = times32(capacity.level(&*ledger), terms.units_per_level);
    let available = capacity.value(&*ledger, comptime!(RailCapacityField::Available));
    let demand = capacity.value(&*ledger, comptime!(RailCapacityField::Demand));
    capacity.set(
        ledger,
        comptime!(RailCapacityField::Demand),
        maximum(demand, minus(units, available)),
    );
}

#[cube]
pub fn record_use(ledger: &mut Ledger<'_>, control: &mut [u32], actor: u32, units: Ticks) {
    ledger.increase_good(
        control,
        GoodAccount::Used,
        good_word(Good::Railway),
        actor,
        units,
    );
    ledger.increase(control, Field::Used, actor, units);
}

#[cube]
pub fn close(ledger: &mut Ledger<'_>, tracks: &Tracks, control: &mut [u32], carrier: u32) {
    let firm = tracks.firm(carrier);
    if ledger
        .code::<EnterpriseState>(firm)
        .at_least(EnterpriseState::Liquidating)
    {
        let expired = ledger.value(Field::Railway, firm);
        record_use(ledger, control, firm, expired);
        ledger.set_number(Field::Railway, firm, 0);
        ledger.set_number(Field::RailOperating, firm, 0);
        for at in 0..tracks.held.count(carrier) {
            let region = tracks.held.nth(carrier, at).row();
            RegionalCapacity::new(&tracks.terms, region).set(
                ledger,
                comptime!(RailCapacityField::Available),
                zero(),
            );
        }
    }
}
