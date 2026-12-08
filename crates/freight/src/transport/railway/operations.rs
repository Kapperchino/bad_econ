use super::*;
use bad_econ_domain::codes::word_codes;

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
    next: u32,
}

#[cube]
impl TrackTally {
    fn new() -> TrackTally {
        TrackTally {
            units: 0u32,
            next: 0u32,
        }
    }

    fn add_track(&mut self, network: &RailNetwork, slot: u32, built: u32) {
        let edge = network.segments.get(slot);
        let ordinal = rail_network::segment(network, edge, SegmentRecord::ORDINAL);
        let length = rail_network::track_length(network, edge);
        self.units += select(ordinal < built, length, 0);
        self.next += select(ordinal == built, length, 0);
    }

    fn add_level(&mut self, level: u32) {
        self.units += max(level, 1) - 1;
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
}

#[cube]
fn supplied(ledger: &Ledger<'_>, firm: u32, units: u32, #[comptime] plan: MaterialPlan) -> bool {
    let config = ledger.config;
    let mut funded = true;
    for index in 0..MATERIALS {
        let required = times32(
            units,
            rail_network::material_units(&config.transport.rail, plan, index),
        );
        funded = funded && !lt(ledger.value_at(material(index), firm), required);
    }
    funded
}

#[cube]
fn consume(
    ledger: &mut Ledger<'_>,
    control: &mut [u32],
    firm: u32,
    units: u32,
    #[comptime] plan: MaterialPlan,
) {
    let config = ledger.config;
    for index in 0..MATERIALS {
        let good = material(index);
        let required = times32(
            units,
            rail_network::material_units(&config.transport.rail, plan, index),
        );
        let remaining = minus(ledger.value_at(good, firm), required);
        ledger.set_at(good, firm, remaining);
        ledger.increase_good(control, GoodAccount::Used, good, firm, required);
        ledger.increase(control, Field::Used, firm, required);
    }
}

#[cube]
pub fn offer_crew_jobs(economy: &mut EconomyView<'_>, control: &mut [u32], firm: u32) {
    let config = economy.ledger.config;
    let built = economy.ledger.number(Field::RailBuilt, firm);
    let mut segments = 0;
    for company in 0..config.transport.rail.company_count {
        if rail_network::company(&config.transport.rail, company, CompanyRecord::FIRM) == firm {
            segments += rail_network::owned_segments(&config.transport.rail, company).len();
        }
    }
    let minutes = economy.ledger.number(Field::LaborMinutes, firm);
    let cart_crews = 1 + ceildiv(
        economy.ledger.number(Field::CartageMinutes, firm),
        max(minutes, 1),
    );
    let requested = cart_crews
        + ceildiv(
            built,
            comptime!(bad_econ_domain::railway::SEGMENTS_PER_CREW),
        )
        + u32::cast_from(segments > built);
    let limit = economy.actors.capacity(firm);
    let budget = crate::firms::ShiftBudget::new(&economy.ledger, control, firm);
    let funded = divide(budget.cash, max(budget.pay, 1));
    let operating = economy
        .ledger
        .code::<EnterpriseState>(firm)
        .is(EnterpriseState::Operating);
    let jobs = minimum(
        funded,
        ticks(select(operating, min(requested, limit), 0), 0),
    );
    economy.ledger.set(Field::Plan, firm, jobs);
    economy.ledger.set(Field::Slots, firm, jobs);
}

#[cube]
pub fn infrastructure(economy: &mut EconomyView<'_>, control: &mut [u32], members: &Members) {
    let config = economy.ledger.config;
    let company = members.group;
    if company < config.transport.rail.company_count {
        let firm = rail_network::company(&config.transport.rail, company, CompanyRecord::FIRM);
        let built = economy.ledger.number(Field::RailBuilt, firm);
        let mut tally = TrackTally::new();
        let tracks = rail_network::owned_segments(&config.transport.rail, company);
        let mut slot = tracks.start + members.unit;
        while slot < tracks.end {
            tally.add_track(&config.transport.rail, slot, built);
            slot += members.width;
        }
        let owned = rail_network::owned_regions(&config.transport.rail, company);
        let mut slot = owned.start + members.unit;
        while slot < owned.end {
            let capacity = RegionalCapacity::new(
                &config.transport.rail,
                config.transport.rail.regions.get(slot),
            );
            tally.add_level(capacity.level(&economy.ledger));
            slot += members.width;
        }
        let units = parallel::reduce::<u32>(tally.units, comptime!(Reduction::Sum), members);
        let next = parallel::reduce::<u32>(tally.next, comptime!(Reduction::Sum), members);
        let mut built_count = Shared::<u32>::new();
        let mut service = Shared::<u32>::new();
        let mut budget = Shared::<u32>::new();
        if members.unit == 0 {
            let active = economy
                .ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating);
            let crew = economy.ledger.number(Field::Plan, firm)
                - economy.ledger.number(Field::Slots, firm);
            let upkeep_crew = ceildiv(
                built,
                comptime!(bad_econ_domain::railway::SEGMENTS_PER_CREW),
            );
            let maintained = active
                && crew >= max(upkeep_crew, 1)
                && supplied(&economy.ledger, firm, units, MaterialPlan::Maintenance);
            if maintained {
                consume(
                    &mut economy.ledger,
                    control,
                    firm,
                    units,
                    MaterialPlan::Maintenance,
                );
            }
            let build = maintained
                && crew > upkeep_crew
                && next > 0
                && supplied(&economy.ledger, firm, next, MaterialPlan::Construction);
            if build {
                consume(
                    &mut economy.ledger,
                    control,
                    firm,
                    next,
                    MaterialPlan::Construction,
                );
            }
            let rail_crews = select(maintained, upkeep_crew, 0) + u32::cast_from(build);
            let shift = economy.ledger.number(Field::LaborMinutes, firm);
            economy
                .ledger
                .set_number(Field::CartageCapacity, firm, (crew - rail_crews) * shift);
            *built_count = built + u32::cast_from(build);
            *service = u32::cast_from(maintained);
            let mut affordable = ticks(config.transport.rail.region_count, 0);
            for index in 0..MATERIALS {
                affordable = minimum(
                    affordable,
                    divide(
                        economy.ledger.value_at(material(index), firm),
                        rail_network::material_units(
                            &config.transport.rail,
                            MaterialPlan::Construction,
                            index,
                        ),
                    ),
                );
            }
            *budget = affordable.extract(LOW_WORD);
            economy
                .ledger
                .set_number(Field::RailBuilt, firm, *built_count);
            economy.ledger.set_number(
                Field::RailOperating,
                firm,
                select(maintained, *built_count, 0),
            );
            let expired = economy.ledger.value(Field::Railway, firm);
            record_use(&mut economy.ledger, control, firm, expired);
        }
        sync_storage();
        let expanding = crate::firms::expands(&*economy, firm);
        let maintained = *service != 0;
        let mut remaining = *budget;
        let mut upgrades = 0u32;
        let mut capacity = 0u64;
        let mut cursor = 0u32;
        while cursor < config.transport.rail.region_count {
            let region = cursor + members.unit;
            let mut own = false;
            let mut level = 0u32;
            let mut requested = 0u32;
            if region < config.transport.rail.region_count {
                own = rail_network::region(&config.transport.rail, region, RegionRecord::COMPANY)
                    == company;
                if own {
                    let region_capacity = RegionalCapacity::new(&config.transport.rail, region);
                    level = max(
                        region_capacity.level(&economy.ledger),
                        u32::cast_from(
                            rail_network::region(
                                &config.transport.rail,
                                region,
                                RegionRecord::FIRST_SEGMENT,
                            ) < *built_count,
                        ),
                    );
                    let demand = region_capacity
                        .value(&economy.ledger, comptime!(RailCapacityField::Demand));
                    requested = u32::cast_from(
                        maintained
                            && expanding
                            && rail_network::upgrade_wanted(&config.transport.rail, level, demand),
                    );
                }
            }
            let prefix = parallel::prefix_sum::<u32>(requested, members);
            level += u32::cast_from(requested > 0 && prefix.inclusive <= remaining);
            let applied = min(remaining, prefix.total);
            remaining -= applied;
            upgrades += applied;
            if own {
                let region_capacity = RegionalCapacity::new(&config.transport.rail, region);
                let units = level * config.transport.rail.units_per_level;
                region_capacity.set(
                    &mut economy.ledger,
                    comptime!(RailCapacityField::Level),
                    ticks(level, 0),
                );
                region_capacity.set(
                    &mut economy.ledger,
                    comptime!(RailCapacityField::Available),
                    ticks(select(maintained, units, 0), 0),
                );
                capacity += u64::cast_from(units);
            }
            cursor += members.width;
        }
        let total = parallel::sum_wide(capacity, members);
        if members.unit == 0 {
            consume(
                &mut economy.ledger,
                control,
                firm,
                upgrades,
                MaterialPlan::Construction,
            );
            let capacity = ticks(
                u32::cast_from(total.value),
                u32::cast_from(total.value >> 32),
            );
            let production = select(maintained, capacity, zero());
            economy.ledger.set(Field::RailCapacity, firm, capacity);
            economy.ledger.set(Field::Railway, firm, production);
            economy
                .ledger
                .increase(control, Field::Produced, firm, production);
            economy
                .ledger
                .increase(control, Field::UnscaledProduced, firm, production);
            economy.ledger.set_number(Field::RailRevenue, firm, 0);
        }
    }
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
                for slot in owned.start..owned.end {
                    let capacity = RegionalCapacity::new(
                        &config.transport.rail,
                        config.transport.rail.regions.get(slot),
                    );
                    let level = capacity.level(&economy.ledger);
                    let demand =
                        capacity.value(&economy.ledger, comptime!(RailCapacityField::Demand));
                    tally.add_level(level);
                    tally.next += u32::cast_from(
                        expanding
                            && rail_network::upgrade_wanted(&config.transport.rail, level, demand),
                    );
                }
                let units = tally.units;
                let next = tally.next;
                for index in 0..MATERIALS {
                    if good == material(index) {
                        let construction = times32(
                            next,
                            rail_network::material_units(
                                &config.transport.rail,
                                MaterialPlan::Construction,
                                index,
                            ),
                        );
                        let upkeep = times(
                            times32(
                                units + next,
                                rail_network::material_units(
                                    &config.transport.rail,
                                    MaterialPlan::Maintenance,
                                    index,
                                ),
                            ),
                            config.coverage + config.ring,
                        )
                        .value;
                        wanted = plus(construction, upkeep).value;
                    }
                }
            }
        }
    }
    wanted
}

#[cube]
pub fn dormant_demand(ledger: &mut Ledger<'_>, members: &Members) {
    let config = ledger.config;
    let region = members.item;
    if region < config.transport.rail.region_count {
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
pub fn close(ledger: &mut Ledger<'_>, control: &mut [u32], members: &Members) {
    let config = ledger.config;
    let company = members.item;
    if company < config.transport.rail.company_count {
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
}
