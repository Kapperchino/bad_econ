use super::*;
use bad_econ_core::table::narrowed;
use bad_econ_domain::codes::word_codes;
use bad_econ_domain::railway::FUEL_UNITS;
use bad_econ_world::firms::Workday;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RailMaterial { Coal = 0, Steel = 1 => STEEL, Locomotives = 2 => LOCOMOTIVES }
}

const MATERIALS: u32 = RailMaterial::ALL.len() as u32;

#[cube]
fn material(index: u32) -> u32 {
    let mut good = good_word(Good::Coal);
    match index {
        RailMaterial::STEEL => good = good_word(Good::Steel),
        RailMaterial::LOCOMOTIVES => good = good_word(Good::Locomotives),
        _ => (),
    }
    good
}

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

    fn survey(ledger: &Ledger<'_>, company: u32, built: u32) -> TrackTally {
        let network = &ledger.config.transport.rail;
        let mut tally = TrackTally::new();
        let tracks = rail_network::owned_segments(network, company);
        for slot in tracks.start..tracks.end {
            tally.add_track(network, slot, built);
        }
        let owned = rail_network::owned_regions(network, company);
        for slot in owned.start..owned.end {
            tally
                .add_level(RegionalCapacity::new(network, network.regions.get(slot)).level(ledger));
        }
        tally
    }

    fn add_track(&mut self, network: &RailNetwork, slot: u32, built: u32) {
        let edge = network.segments.get(slot);
        let ordinal = rail_network::segment(network, edge, SegmentRecord::ORDINAL);
        let length = rail_network::track_length(network, edge);
        self.units += select(ordinal < built, length, 0);
        self.next += select(ordinal == built, length, 0);
    }

    fn add_level(&mut self, level: u32) {
        self.levels += max(level, 1) - 1;
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum MaterialPlan {
    Construction,
    Maintenance,
}

impl MaterialPlan {
    pub(super) const fn offset(self) -> u32 {
        match self {
            Self::Construction => 0,
            Self::Maintenance => MATERIALS,
        }
    }

    const fn track_units(self) -> u32 {
        match self {
            Self::Construction => 1,
            Self::Maintenance => bad_econ_domain::railway::MAINTENANCE_TRACK_UNITS,
        }
    }
}

#[cube]
fn required(
    config: &EconomyConfig,
    units: u32,
    #[comptime] plan: MaterialPlan,
    index: u32,
) -> Ticks {
    CheckedTicks::ceiling_ratio(
        ticks(units, 0),
        rail_network::material_units(&config.transport.rail, plan, index),
        comptime!(plan.track_units()),
    )
    .value
}

#[cube]
fn wear(config: &EconomyConfig, units: u32, index: u32, phase: u32) -> Ticks {
    let rate = times32(
        units,
        rail_network::material_units(&config.transport.rail, MaterialPlan::Maintenance, index),
    );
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
fn fuel_rate(config: &EconomyConfig) -> u32 {
    config
        .transport
        .rail
        .materials
        .get(comptime!(2 * MATERIALS))
}

#[cube]
fn fuel_reach(config: &EconomyConfig, coal: Ticks) -> u32 {
    minimum(
        divide(
            times(coal, comptime!(FUEL_UNITS)).value,
            max(fuel_rate(config), 1),
        ),
        ticks(u32::MAX, 0),
    )
    .extract(LOW_WORD)
}

#[cube]
pub fn fuel_burned(config: &EconomyConfig, units: Ticks) -> Ticks {
    CheckedTicks::ceiling_ratio(units, fuel_rate(config), comptime!(FUEL_UNITS)).value
}

#[cube]
fn supplied(ledger: &Ledger<'_>, firm: u32, units: u32, #[comptime] plan: MaterialPlan) -> bool {
    let config = ledger.config;
    let mut funded = true;
    for index in 0..MATERIALS {
        funded = funded
            && !lt(
                ledger.good_value(GoodAccount::Inventory, material(index), firm),
                required(config, units, plan, index),
            );
    }
    funded
}

#[cube]
fn upkeep_reach(ledger: &Ledger<'_>, firm: u32, units: u32) -> u32 {
    let config = ledger.config;
    let mut reach = ticks(units, 0);
    for index in 0..MATERIALS {
        let required =
            rail_network::material_units(&config.transport.rail, MaterialPlan::Maintenance, index);
        let stocked = ratio(
            ledger.good_value(GoodAccount::Inventory, material(index), firm),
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
fn construct(ledger: &mut Ledger<'_>, control: &mut [u32], firm: u32, units: u32) {
    let config = ledger.config;
    for index in 0..MATERIALS {
        let amount = required(config, units, MaterialPlan::Construction, index);
        draw(ledger, control, firm, material(index), amount);
    }
}

#[cube]
fn maintain(ledger: &mut Ledger<'_>, control: &mut [u32], firm: u32, units: u32, phase: u32) {
    let config = ledger.config;
    for index in 0..MATERIALS {
        let amount = wear(config, units, index, phase);
        draw(ledger, control, firm, material(index), amount);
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
                firm,
                tally.units,
                MaterialPlan::Maintenance,
            );
        let reach = upkeep_reach(&economy.ledger, firm, tally.units + tally.levels);
        let upkept = select(maintained, max(reach, tally.units) - tally.units, 0);
        if maintained {
            maintain(
                &mut economy.ledger,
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
                firm,
                tally.next,
                MaterialPlan::Construction,
            );
        if build {
            construct(&mut economy.ledger, control, firm, tally.next);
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
fn affordable_upgrades(ledger: &Ledger<'_>, firm: u32) -> u32 {
    let network = &ledger.config.transport.rail;
    let mut affordable = ticks(network.region_count, 0);
    for index in 0..MATERIALS {
        affordable = minimum(
            affordable,
            divide(
                ledger.good_value(GoodAccount::Inventory, material(index), firm),
                rail_network::material_units(network, MaterialPlan::Construction, index),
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
    fn run(&mut self, ledger: &mut Ledger<'_>, company: u32) {
        let network = &ledger.config.transport.rail;
        let owned = rail_network::owned_regions(network, company);
        for slot in owned.start..owned.end {
            self.serve(ledger, network.regions.get(slot));
        }
    }

    fn serve(&mut self, ledger: &mut Ledger<'_>, region: u32) {
        let network = &ledger.config.transport.rail;
        let track = RegionalCapacity::new(network, region);
        let standing = track.level(&*ledger);
        let laid = u32::cast_from(
            rail_network::region(network, region, RegionRecord::FIRST_SEGMENT) < self.built,
        );
        let level = max(standing, laid);
        let demand = track.value(&*ledger, comptime!(RailCapacityField::Demand));
        let extra = max(standing, 1) - 1;
        let upkept = min(extra, self.upkeep);
        self.upkeep -= upkept;
        let wanted =
            u32::cast_from(self.expanding && rail_network::upgrade_wanted(network, level, demand));
        let upgraded = min(wanted, self.budget);
        self.budget -= upgraded;
        self.upgrades += upgraded;
        let level = level + upgraded;
        let served = select(level > 0, 1 + upkept + upgraded, 0) * network.units_per_level;
        let available = min(select(self.maintained, served, 0), self.fuel);
        self.fuel -= available;
        track.set(ledger, comptime!(RailCapacityField::Level), ticks(level, 0));
        track.set(
            ledger,
            comptime!(RailCapacityField::Available),
            ticks(available, 0),
        );
        self.capacity += u64::cast_from(level * network.units_per_level);
        self.operating += u64::cast_from(available);
    }
}

#[cube]
pub fn infrastructure(
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    company: u32,
    cycle: u32,
) {
    let config = economy.ledger.config;
    let firm = rail_network::company(&config.transport.rail, company, CompanyRecord::FIRM);
    let built = economy.ledger.number(Field::RailBuilt, firm);
    let tally = TrackTally::survey(&economy.ledger, company, built);
    let work = TrackWork::carry_out(economy, control, firm, &tally, cycle);
    let fuel = fuel_reach(
        config,
        economy
            .ledger
            .good_value(GoodAccount::Inventory, good_word(Good::Coal), firm),
    );
    let budget = affordable_upgrades(&economy.ledger, firm);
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
    service.run(&mut economy.ledger, company);
    construct(&mut economy.ledger, control, firm, service.upgrades);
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
pub fn demand(economy: &mut EconomyView<'_>, firm: u32, good: u32) -> Ticks {
    let config = economy.ledger.config;
    let mut wanted = zero();
    let requested_material = good == good_word(Good::Coal)
        || good == good_word(Good::Steel)
        || good == good_word(Good::Locomotives);
    if comptime!(config.transport.rail.service == RailService::Operating)
        && requested_material
        && economy.actors.kind(firm).produces(Good::Railway)
    {
        for company in 0..config.transport.rail.company_count {
            if rail_network::company(&config.transport.rail, company, CompanyRecord::FIRM) == firm {
                let built = economy.ledger.number(Field::RailBuilt, firm);
                let mut tally = TrackTally::new();
                let tracks = rail_network::owned_segments(&config.transport.rail, company);
                for slot in tracks.start..tracks.end {
                    tally.add_track(&config.transport.rail, slot, built);
                }
                let expanding = crate::firms::expands(&*economy, firm);
                let owned = rail_network::owned_regions(&config.transport.rail, company);
                let mut carried = 0u32;
                for slot in owned.start..owned.end {
                    let capacity = RegionalCapacity::new(
                        &config.transport.rail,
                        config.transport.rail.regions.get(slot),
                    );
                    let level = capacity.level(&economy.ledger);
                    carried += level * config.transport.rail.units_per_level;
                    let demand =
                        capacity.value(&economy.ledger, comptime!(RailCapacityField::Demand));
                    tally.add_level(level);
                    tally.next += u32::cast_from(
                        expanding
                            && rail_network::upgrade_wanted(&config.transport.rail, level, demand),
                    );
                }
                let units = tally.units + tally.levels;
                let next = tally.next;
                for index in 0..MATERIALS {
                    if good == material(index) {
                        let construction =
                            required(config, next, MaterialPlan::Construction, index);
                        let upkeep = CheckedTicks::ceiling_ratio(
                            times32(units + next, config.coverage + config.ring),
                            rail_network::material_units(
                                &config.transport.rail,
                                MaterialPlan::Maintenance,
                                index,
                            ),
                            comptime!(MaterialPlan::Maintenance.track_units()),
                        )
                        .value;
                        wanted = plus(construction, upkeep).value;
                    }
                }
                let running = fuel_burned(config, times32(carried, config.coverage + config.ring));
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
pub fn dormant_demand(ledger: &mut Ledger<'_>, region: u32) {
    let config = ledger.config;
    let capacity = RegionalCapacity::new(&config.transport.rail, region);
    let units = times32(
        capacity.level(&*ledger),
        config.transport.rail.units_per_level,
    );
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
pub fn close(ledger: &mut Ledger<'_>, control: &mut [u32], company: u32) {
    let config = ledger.config;
    let firm = rail_network::company(&config.transport.rail, company, CompanyRecord::FIRM);
    if ledger
        .code::<EnterpriseState>(firm)
        .at_least(EnterpriseState::Liquidating)
    {
        let expired = ledger.value(Field::Railway, firm);
        record_use(ledger, control, firm, expired);
        ledger.set_number(Field::Railway, firm, 0);
        ledger.set_number(Field::RailOperating, firm, 0);
        let owned = rail_network::owned_regions(&config.transport.rail, company);
        for slot in owned.start..owned.end {
            let capacity = RegionalCapacity::new(
                &config.transport.rail,
                config.transport.rail.regions.get(slot),
            );
            capacity.set(ledger, comptime!(RailCapacityField::Available), zero());
        }
    }
}
