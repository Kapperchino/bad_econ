use super::*;

#[cube]
fn material(index: u32) -> u32 {
    let mut good = good_word(Good::Coal);
    match index {
        1 => good = good_word(Good::Steel),
        2 => good = good_word(Good::Locomotives),
        _ => (),
    }
    good
}

const MATERIALS: u32 = 3;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum MaterialPlan {
    Construction,
    Maintenance,
}

impl MaterialPlan {
    const fn offset(self) -> u32 {
        match self {
            Self::Construction => 0,
            Self::Maintenance => MATERIALS,
        }
    }
}

#[cube]
impl RailNetwork {
    fn material_units(&self, #[comptime] plan: MaterialPlan, index: u32) -> u32 {
        self.materials.get(comptime!(plan.offset()) + index)
    }
}

#[cube]
fn supplied(ledger: &Ledger<'_>, firm: u32, units: u32, #[comptime] plan: MaterialPlan) -> bool {
    let config = ledger.config;
    let mut funded = true;
    for index in 0..MATERIALS {
        let required = times32(units, config.railway.material_units(plan, index));
        funded = funded && !lt(ledger.value_at(material(index), firm), required);
    }
    funded
}

#[cube]
fn consume(
    ledger: &mut Ledger<'_>,
    control: &[Atomic<u32>],
    firm: u32,
    units: u32,
    #[comptime] plan: MaterialPlan,
) {
    let config = ledger.config;
    for index in 0..MATERIALS {
        let good = material(index);
        let required = times32(units, config.railway.material_units(plan, index));
        let remaining = minus(ledger.value_at(good, firm), required);
        ledger.set_at(good, firm, remaining);
        ledger.increase_good(control, GoodAccount::Used, good, firm, required);
        ledger.increase(control, Field::Used, firm, required);
    }
}

#[cube]
pub(in crate::simulation::economy) fn offer_crew_jobs(
    economy: &mut EconomyView<'_>,
    control: &[Atomic<u32>],
    firm: u32,
) {
    let config = economy.ledger.config;
    let built = economy.ledger.number(Field::RailBuilt, firm);
    let mut segments = 0;
    for index in 0..config.railway.segment_count {
        let company = config.railway.segment(index, SegmentRecord::OWNER);
        segments += u32::cast_from(config.railway.company(company, CompanyRecord::FIRM) == firm);
    }
    let minutes = economy.ledger.number(Field::LaborMinutes, firm);
    let cart_crews = 1 + ceildiv(
        economy.ledger.number(Field::CartageMinutes, firm),
        max(minutes, 1),
    );
    let requested = cart_crews
        + ceildiv(built, comptime!(crate::domain::railway::SEGMENTS_PER_CREW))
        + u32::cast_from(segments > built);
    let limit = economy.actors.capacity(firm);
    let budget = employment::ShiftBudget::new(&economy.ledger, control, firm);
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
pub(super) fn infrastructure(
    economy: &mut EconomyView<'_>,
    control: &[Atomic<u32>],
    members: &Members,
) {
    let config = economy.ledger.config;
    let company = members.group;
    if company < config.railway.company_count {
        let firm = config.railway.company(company, CompanyRecord::FIRM);
        let built = economy.ledger.number(Field::RailBuilt, firm);
        let mut units = 0u32;
        let mut next = 0u32;
        let mut edge = members.unit;
        while edge < config.railway.segment_count {
            let own = config.railway.segment(edge, SegmentRecord::OWNER) == company;
            let ordinal = config.railway.segment(edge, SegmentRecord::ORDINAL);
            let length = config.railway.track_length(edge);
            units += select(own && ordinal < built, length, 0);
            next += select(own && ordinal == built, length, 0);
            edge += members.width;
        }
        let mut region = members.unit;
        while region < config.railway.region_count {
            if config.railway.region(region, RegionRecord::COMPANY) == company {
                let capacity = RegionalCapacity::new(&config.railway, region);
                let level = capacity.level(&economy.ledger);
                units += max(level, 1) - 1;
            }
            region += members.width;
        }
        units = parallel::reduce::<u32>(units, comptime!(Reduction::Sum), members);
        next = parallel::reduce::<u32>(next, comptime!(Reduction::Sum), members);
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
            let upkeep_crew = ceildiv(built, comptime!(crate::domain::railway::SEGMENTS_PER_CREW));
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
            let mut affordable = ticks(config.railway.region_count, 0);
            for index in 0..MATERIALS {
                affordable = minimum(
                    affordable,
                    divide(
                        economy.ledger.value_at(material(index), firm),
                        config
                            .railway
                            .material_units(MaterialPlan::Construction, index),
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
        let expanding = enterprises::expands(&*economy, firm);
        let maintained = *service != 0;
        let mut remaining = *budget;
        let mut upgrades = 0u32;
        let mut capacity = 0u64;
        let mut cursor = 0u32;
        while cursor < config.railway.region_count {
            let region = cursor + members.unit;
            let mut own = false;
            let mut level = 0u32;
            let mut requested = 0u32;
            if region < config.railway.region_count {
                own = config.railway.region(region, RegionRecord::COMPANY) == company;
                if own {
                    let region_capacity = RegionalCapacity::new(&config.railway, region);
                    level = max(
                        region_capacity.level(&economy.ledger),
                        u32::cast_from(
                            config.railway.region(region, RegionRecord::FIRST_SEGMENT)
                                < *built_count,
                        ),
                    );
                    let demand = region_capacity
                        .value(&economy.ledger, comptime!(RailCapacityField::Demand));
                    requested = u32::cast_from(
                        maintained
                            && expanding
                            && level > 0
                            && level < MAX_TRACK_LEVEL
                            && lt(times32(level, config.railway.units_per_level), demand),
                    );
                }
            }
            let prefix = parallel::prefix_sum::<u32>(requested, members);
            level += u32::cast_from(requested > 0 && prefix.inclusive <= remaining);
            let applied = min(remaining, prefix.total);
            remaining -= applied;
            upgrades += applied;
            if own {
                let region_capacity = RegionalCapacity::new(&config.railway, region);
                let units = level * config.railway.units_per_level;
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
pub(in crate::simulation::economy) fn demand(
    economy: &mut EconomyView<'_>,
    firm: u32,
    good: u32,
) -> Ticks {
    let config = economy.ledger.config;
    let mut wanted = zero();
    let requested_material = good == good_word(Good::Coal)
        || good == good_word(Good::Steel)
        || good == good_word(Good::Locomotives);
    if comptime!(config.railway.enabled == Feature::Enabled)
        && requested_material
        && economy.actors.kind(firm).produces(Good::Railway)
    {
        for company in 0..config.railway.company_count {
            if config.railway.company(company, CompanyRecord::FIRM) == firm {
                let built = economy.ledger.number(Field::RailBuilt, firm);
                let mut units = 0;
                let mut next = 0;
                let tracks = config.railway.owned_segments(company);
                for slot in tracks.start..tracks.end {
                    let edge = config.railway.segments.get(slot);
                    let ordinal = config.railway.segment(edge, SegmentRecord::ORDINAL);
                    let length = config.railway.track_length(edge);
                    units += select(ordinal < built, length, 0);
                    next += select(ordinal == built, length, 0);
                }
                let expanding = enterprises::expands(&*economy, firm);
                let owned = config.railway.owned_regions(company);
                for slot in owned.start..owned.end {
                    let region = config.railway.regions.get(slot);
                    let capacity = RegionalCapacity::new(&config.railway, region);
                    let level = capacity.level(&economy.ledger);
                    let demand =
                        capacity.value(&economy.ledger, comptime!(RailCapacityField::Demand));
                    units += max(level, 1) - 1;
                    let upgrade = expanding
                        && level > 0
                        && level < MAX_TRACK_LEVEL
                        && lt(times32(level, config.railway.units_per_level), demand);
                    next += u32::cast_from(upgrade);
                }
                for index in 0..MATERIALS {
                    if good == material(index) {
                        let construction = times32(
                            next,
                            config
                                .railway
                                .material_units(MaterialPlan::Construction, index),
                        );
                        let upkeep = times(
                            times32(
                                units + next,
                                config
                                    .railway
                                    .material_units(MaterialPlan::Maintenance, index),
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
pub(super) fn dormant_demand(ledger: &mut Ledger<'_>, members: &Members) {
    let config = ledger.config;
    let region = members.item;
    if region < config.railway.region_count {
        let capacity = RegionalCapacity::new(&config.railway, region);
        let units = times32(capacity.level(&*ledger), config.railway.units_per_level);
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
pub(super) fn record_use(
    ledger: &mut Ledger<'_>,
    control: &[Atomic<u32>],
    actor: u32,
    units: Ticks,
) {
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
pub(super) fn close(ledger: &mut Ledger<'_>, control: &[Atomic<u32>], members: &Members) {
    let config = ledger.config;
    let company = members.item;
    if company < config.railway.company_count {
        let firm = config.railway.company(company, CompanyRecord::FIRM);
        if ledger
            .code::<EnterpriseState>(firm)
            .at_least(EnterpriseState::Liquidating)
        {
            let expired = ledger.value(Field::Railway, firm);
            record_use(ledger, control, firm, expired);
            ledger.set_number(Field::Railway, firm, 0);
            ledger.set_number(Field::RailOperating, firm, 0);
            for region in 0..config.railway.region_count {
                if config.railway.region(region, RegionRecord::COMPANY) == company {
                    let capacity = RegionalCapacity::new(&config.railway, region);
                    capacity.set(ledger, comptime!(RailCapacityField::Available), zero());
                }
            }
        }
    }
}
