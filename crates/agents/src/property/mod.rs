pub use bad_econ_world::configuration::PropertyRegionRecord;
pub mod landlords;
pub mod premises;
pub mod rent;

use crate::*;
use bad_econ_compute::parallel::search::{SortedProbe, SortedProbeExpand, partition_point};
use bad_econ_compute::storage::rows::RecordView;
use bad_econ_core::{
    schedule::{Schedule, tiled},
    system,
    system::{Res, Resource, RowId},
};
use bad_econ_domain::{
    Economy, Scenario,
    codes::word_codes,
    enterprise::{EnterpriseModel, HouseholdProduction},
    food::WheatHusbandry,
    industry::ProductionScale,
    property::{CONSTRUCTION_WORK_PER_PLOT, ProjectStatus, PropertyUse},
};
use bad_econ_world::{
    host::{Books, Control},
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, actor},
    world::World,
};

const CONSOLIDATION_WORKGROUP: usize = 256;

word_codes! {
    #[derive(Clone, Copy)]
    enum ConsolidationState {
        Ineligible = 0,
        Building = 1,
        Ready = 2,
    }
}

#[derive(CubeType, CubeLaunch)]
struct LandIndex {
    spatial: Words,
}

impl Resource for LandIndex {
    const NAME: &'static str = "spatial_index";
}

#[system(over = Actor)]
#[access(
    reads(enterprise_model, enterprise_status, estate_settled),
    writes(
        construction_days_remaining,
        construction_remaining,
        project_status,
        property_region,
        property_use,
        requested_plots,
        requested_work,
        reserved_plots
    )
)]
fn register_property(id: RowId, books: Books) {
    let mut economy = EconomyView::of(&books);
    PropertySite::new(id.row).initialize(&mut economy);
}

#[system(threads)]
#[access(
    reads(Actor::estate_settled, Actor::occupied_plots, Actor::property_region),
    writes(
        Actor::crop_work,
        Actor::displaced_plots,
        Actor::goods_used,
        Actor::inventory,
        Actor::land_plots,
        Actor::construction_remaining,
        Actor::project_status,
        Actor::requested_plots,
        Actor::requested_work,
        Actor::reserved_plots,
        Actor::used
    )
)]
fn allocate_land(books: Books, mut control: Control, members: Members) {
    let mut economy = EconomyView::of(&books);
    allocate(&mut economy, &mut control.words, members.item);
}

#[system(over = Actor)]
#[access(
    reads(
        plant_method,
        enterprise_model,
        input_ticks,
        output_ticks,
        requested_plots,
        sales,
        workers_per_plot
    ),
    writes(
        installed_tools,
        construction_days_remaining,
        construction_remaining,
        enterprise_status,
        goods_consumed,
        goods_used,
        installed_capital,
        inventory,
        maintenance_days,
        maintenance_work,
        occupied_plots,
        pending_capacity,
        project_status,
        reserved_plots,
        used
    )
)]
pub fn build_property(id: RowId, books: Books, mut control: Control) {
    let mut economy = EconomyView::of(&books);
    PropertySite::new(id.row).construct(&mut economy, &mut control.words);
}

#[system(threads)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::labor_minutes,
        Actor::output_ticks,
        Actor::pending_capacity,
        Actor::project_status
    ),
    writes(
        Actor::crop_work,
        Actor::displaced_plots,
        Actor::goods_used,
        Actor::inventory,
        Actor::land_plots,
        Actor::occupied_plots,
        Actor::used
    )
)]
fn consolidate_farms(books: Books, mut control: Control, land: Res<LandIndex>, members: Members) {
    let mut economy = EconomyView::of(&books);
    consolidate(
        &mut economy,
        &land.get().spatial,
        &mut control.words,
        &members,
    );
}

pub fn schedule_regions<C: Hosted>(schedule: &mut Schedule<C>, scenario: &Scenario) {
    scenario.config().property.iter().for_each(|_| {
        schedule
            .stage("register_property", register_property)
            .within(Phase::Opening, Slot::Main)
            .stage(
                "allocate_land",
                tiled(allocate_land, |context: &C| {
                    let World {
                        device, economy, ..
                    } = context.world();
                    let words = economy.config.property_regions.meta.num_elements();
                    Tiling::whole(
                        ITEMS,
                        words / PropertyRegionRecord::WORDS,
                        device.workgroup(),
                    )
                }),
            )
            .within(Phase::Opening, Slot::Main);
    });
}

pub fn schedule_consolidation<C: Hosted>(schedule: &mut Schedule<C>, scenario: &Scenario) {
    let config = scenario.config();
    if let (None, Economy::Industrial, HouseholdProduction::Available { .. }) = (
        &config.property,
        config.economy,
        &config.household_production,
    ) {
        schedule
            .resource::<LandIndex>(|context: &mut C| {
                Ok(LandIndexLaunch {
                    spatial: context.world().economy.spatial.buffer_arg(),
                })
            })
            .stage(
                "consolidate_farms",
                tiled(consolidate_farms, |_: &C| {
                    Tiling::whole(ITEMS, 1, CONSOLIDATION_WORKGROUP as u32)
                }),
            )
            .within(Phase::AccountsDecisions, Slot::Main);
    }
}

#[cube]
fn consolidation_status(economy: &EconomyView<'_>, farm: u32) -> Code<ConsolidationState> {
    let config = economy.ledger.config;
    let output = economy.ledger.number(Field::OutputTicks, farm);
    let labor = economy.ledger.number(Field::LaborMinutes, farm);
    let operating = economy
        .ledger
        .code::<EnterpriseState>(farm)
        .is(EnterpriseState::Operating);
    let producer = economy
        .ledger
        .code::<EnterpriseModel>(farm)
        .is(EnterpriseModel::Producer);
    let completed = !PropertySite::new(farm).has_construction_project(&economy.ledger);
    let labor_efficient =
        if comptime!(config.food.commercial_wheat == WheatHusbandry::NorfolkFourCourse)
            && config.home.seasonal()
        {
            output * 365 * config.home.cultivation_minutes
                > labor * farming::CropCalendar::new(config).paid_days(good_word(Good::Grain))
        } else {
            output * config.home.cultivation_minutes > labor
        };
    Code::<ConsolidationState>::select(
        operating
            && producer
            && output * 365 > config.home.annual_yield_per_plot
            && labor_efficient,
        Code::<ConsolidationState>::select(
            completed,
            Code::<ConsolidationState>::of(ConsolidationState::Ready),
            Code::<ConsolidationState>::of(ConsolidationState::Building),
        ),
        Code::<ConsolidationState>::of(ConsolidationState::Ineligible),
    )
}

#[cube]
fn consolidate(
    economy: &mut EconomyView<'_>,
    spatial: &Words,
    control: &mut [u32],
    members: &Members,
) {
    let config = economy.ledger.config;
    let farms = config.grain_farms.len() - 1;
    let mut statuses = Shared::<[u32]>::new_slice(CONSOLIDATION_WORKGROUP);
    let mut start = 0u32;
    while start < farms {
        let farm = config.grain_farms.get(min(start + members.unit, farms - 1));
        statuses[members.unit as usize] = Code::<ConsolidationState>::select(
            start + members.unit < farms,
            consolidation_status(&*economy, farm),
            Code::<ConsolidationState>::of(ConsolidationState::Ineligible),
        )
        .bits();
        sync_cube();
        for offset in 0..min(members.width, farms - start) {
            if Code::<ConsolidationState>::load(statuses[offset as usize])
                .is(ConsolidationState::Ready)
            {
                let farm = WordWindow::at(&config.grain_farms, start).get(offset);
                let output = economy.ledger.number(Field::OutputTicks, farm);
                let required = economy.ledger.number(Field::PendingCapacity, farm);
                let replacement = divide_up(
                    times32(required, output * 365),
                    config.home.annual_yield_per_plot,
                    control,
                );
                consolidate_farm(
                    economy,
                    spatial,
                    control,
                    farm,
                    replacement.extract(LOW_WORD),
                    members,
                );
            }
        }
        sync_cube();
        start += members.width;
    }
}

#[cube]
fn local_plots(economy: &EconomyView<'_>, household: u32) -> u64 {
    let plots = economy.ledger.number(Field::LandPlots, household);
    u64::cast_from(select(
        economy.actors.kind(household).is_household(),
        plots,
        0,
    ))
}

#[derive(CubeType)]
struct LandNeighborhood {
    members: u32,
    borders: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    side: u32,
}

#[cube]
impl LandNeighborhood {
    fn new(actors: &ActorTable, config: &EconomyConfig, farm: u32, radius: u32) -> Self {
        let x = actors.x(farm);
        let y = actors.y(farm);
        let size = ceildiv(config.map_size, QUERY_GRID);
        let side = ceildiv(config.map_size, size);
        let lower_x = (max(x, radius) - radius) / size;
        let lower_y = (max(y, radius) - radius) / size;
        let upper_x = min((x + radius) / size, side - 1);
        let upper_y = min((y + radius) / size, side - 1);
        let segments =
            SpatialSegments::new(config.spatial_side * config.spatial_side, config.actors);
        LandNeighborhood {
            members: segments.query_members(),
            borders: segments.query_offsets(),
            x: lower_x,
            y: lower_y,
            width: upper_x - lower_x + 1,
            height: upper_y - lower_y + 1,
            side,
        }
    }

    fn cell(&self, index: u32) -> u32 {
        self.borders + (self.y + index / self.width) * self.side + self.x + index % self.width
    }

    fn actor(&self, spatial: &Words, index: u32) -> u32 {
        WordWindow::at(spatial, self.members).get(index)
    }

    fn lower_bound(&self, spatial: &Words, cell: u32, actor: u32) -> u32 {
        let probe = MemberBefore {
            members: WordWindow::at(spatial, self.members),
            actor,
        };
        partition_point::<MemberBefore>(&probe, spatial.get(cell), spatial.get(cell + 1))
    }
}

#[derive(CubeType)]
struct MemberBefore {
    members: WordWindow,
    actor: u32,
}

#[cube]
impl SortedProbe for MemberBefore {
    fn precedes(&self, index: u32) -> bool {
        self.members.get(index) < self.actor
    }
}

#[cube]
fn nearby_plots(
    economy: &EconomyView<'_>,
    spatial: &Words,
    farm: u32,
    radius: u32,
    members: &Members,
) -> u64 {
    let config = economy.ledger.config;
    let neighborhood = LandNeighborhood::new(&economy.actors, config, farm, radius);
    let mut plots = u64::new(0);
    for index in 0..neighborhood.width * neighborhood.height {
        let cell = neighborhood.cell(index);
        let mut member = spatial.get(cell) + members.unit;
        let end = spatial.get(cell + 1);
        while member < end {
            let household = neighborhood.actor(spatial, member);
            let grant = local_plots(economy, household);
            plots += select(
                economy.actors.distance(farm, household) <= radius,
                grant,
                u64::new(0),
            );
            member += members.width;
        }
    }
    parallel::reduce::<u64>(plots, comptime!(Reduction::Sum), members)
}

#[cube]
fn consolidate_farm(
    economy: &mut EconomyView<'_>,
    spatial: &Words,
    control: &mut [u32],
    farm: u32,
    required: u32,
    members: &Members,
) {
    let config = economy.ledger.config;
    if required > 0 {
        let mut low = 0;
        let mut high = min(1u32, config.search_radius);
        let mut available = nearby_plots(&*economy, spatial, farm, high, members);
        while high < config.search_radius && available < u64::cast_from(required) {
            low = high + 1;
            high = min(high * 2, config.search_radius);
            available = nearby_plots(&*economy, spatial, farm, high, members);
        }
        while low < high {
            let radius = low + (high - low) / 2;
            let plots = nearby_plots(&*economy, spatial, farm, radius, members);
            let short = plots < u64::cast_from(required);
            low = select(short, radius + 1, low);
            high = select(short, high, radius);
        }
        let radius = low;
        let neighborhood = LandNeighborhood::new(&economy.actors, config, farm, radius);
        let block = ceildiv(config.actors, members.width);
        let start = members.unit * block;
        let end = min(start + block, config.actors);
        let mut closer = u64::new(0);
        let mut boundary = u64::new(0);
        for index in 0..neighborhood.width * neighborhood.height {
            let cell = neighborhood.cell(index);
            let first = neighborhood.lower_bound(spatial, cell, start);
            let last = neighborhood.lower_bound(spatial, cell, end);
            for member in first..last {
                let household = neighborhood.actor(spatial, member);
                let plots = local_plots(&*economy, household);
                let trip = economy.actors.distance(farm, household);
                closer += select(trip < radius, plots, u64::new(0));
                boundary += select(trip == radius, plots, u64::new(0));
            }
        }
        let preceding = parallel::reduce::<u64>(closer, comptime!(Reduction::Sum), members)
            + parallel::prefix_sum::<u64>(boundary, members).inclusive
            - boundary;
        let mut cutoff = Shared::<[u32]>::new_slice(1usize);
        if members.unit == 0 {
            cutoff[0] = config.actors;
        }
        sync_cube();
        if preceding < u64::cast_from(required) && preceding + boundary >= u64::cast_from(required)
        {
            let mut low = start;
            let mut high = end - 1;
            while low < high {
                let middle = low + (high - low) / 2;
                let mut plots = preceding;
                for index in 0..neighborhood.width * neighborhood.height {
                    let cell = neighborhood.cell(index);
                    let first = neighborhood.lower_bound(spatial, cell, start);
                    let last = neighborhood.lower_bound(spatial, cell, middle + 1);
                    for member in first..last {
                        let household = neighborhood.actor(spatial, member);
                        plots += select(
                            economy.actors.distance(farm, household) == radius,
                            local_plots(&*economy, household),
                            u64::new(0),
                        );
                    }
                }
                let short = plots < u64::cast_from(required);
                low = select(short, middle + 1, low);
                high = select(short, high, middle);
            }
            cutoff[0] = low;
        }
        sync_cube();
        let mut acquired = u64::new(0);
        for index in 0..neighborhood.width * neighborhood.height {
            let cell = neighborhood.cell(index);
            let mut member = spatial.get(cell) + members.unit;
            let end = spatial.get(cell + 1);
            while member < end {
                let household = neighborhood.actor(spatial, member);
                let plots = local_plots(&*economy, household);
                let trip = economy.actors.distance(farm, household);
                let selected = plots > u64::new(0)
                    && (trip < radius || trip == radius && household <= cutoff[0]);
                if selected {
                    economy.ledger.increase(
                        control,
                        Field::DisplacedPlots,
                        household,
                        ticks(u32::cast_from(plots), 0),
                    );
                    economy.ledger.set_number(Field::LandPlots, household, 0);
                    economy.ledger.set_number(Field::CropWork, household, 0);
                    PropertySite::new(household).discard_grain(&mut economy.ledger, control);
                    acquired += plots;
                }
                member += members.width;
            }
        }
        let total = parallel::reduce::<u64>(acquired, comptime!(Reduction::Sum), members);
        sync_storage();
        if members.unit == 0 {
            economy.ledger.increase(
                control,
                Field::OccupiedPlots,
                farm,
                ticks(u32::cast_from(total), u32::cast_from(total >> 32)),
            );
        }
        sync_storage();
    }
}

#[cube]
fn property_region(config: &EconomyConfig, region: u32) -> RecordView {
    RecordView::at(
        &config.property_regions,
        region as usize * PropertyRegionRecord::WORDS,
    )
}

#[cube]
fn region_count(config: &EconomyConfig) -> u32 {
    config.property_regions.len() / comptime!(PropertyRegionRecord::WORDS as u32)
}

#[cube]
fn contains(actors: &ActorTable, config: &EconomyConfig, region: u32, actor: u32) -> bool {
    let bounds = property_region(config, region);
    let x = actors.x(actor);
    let y = actors.y(actor);
    x >= bounds.number(PropertyRegionRecord::LOWER_X)
        && y >= bounds.number(PropertyRegionRecord::LOWER_Y)
        && x < bounds.number(PropertyRegionRecord::UPPER_X)
        && y < bounds.number(PropertyRegionRecord::UPPER_Y)
}

#[cube]
fn allocate(economy: &mut EconomyView<'_>, control: &mut [u32], region: u32) {
    let config = economy.ledger.config;
    if region < region_count(config) {
        let capacity = ticks(
            property_region(config, region).number(PropertyRegionRecord::PLOTS),
            0,
        );
        let mut occupied = zero();
        for actor in 0..config.actors {
            if economy.ledger.number(Field::PropertyRegion, actor) == region + 1 {
                occupied = plus(occupied, economy.ledger.value(Field::OccupiedPlots, actor))
                    .record(control);
                occupied = plus(occupied, economy.ledger.value(Field::ReservedPlots, actor))
                    .record(control);
            }
        }
        if lt(capacity, occupied) {
            KernelFaults::new(comptime!(FaultFlags::PROPERTY_CAPACITY)).record(control);
        }
        let mut free = positive(capacity, occupied);
        for actor in 0..config.actors {
            if economy.ledger.number(Field::PropertyRegion, actor) == region + 1 {
                free = PropertySite::new(actor).reserve(&mut economy.ledger, free);
            }
        }
        for actor in 0..config.actors {
            if economy.actors.kind(actor).is_household()
                && contains(&economy.actors, config, region, actor)
            {
                free = PropertySite::new(actor).allocate(&mut economy.ledger, control, free);
            }
        }
    }
}

#[derive(CubeType)]
pub struct PropertySite {
    actor: u32,
}

#[cube]
impl PropertySite {
    pub fn new(actor: u32) -> Self {
        PropertySite { actor }
    }

    fn discard_grain(&self, ledger: &mut Ledger<'_>, control: &mut [u32]) {
        let grain = ledger.value(Field::Grain, self.actor);
        ledger.use_input(control, good_word(Good::Grain), self.actor, grain, grain);
    }

    pub fn scale_output(
        &self,
        ledger: &mut Ledger<'_>,
        control: &mut [u32],
        output: Ticks,
    ) -> Ticks {
        let actor = self.actor;
        let plots = ledger.number(Field::OccupiedPlots, actor);
        if plots > 1 {
            let mut bonus = 0u32;
            #[unroll]
            for level in 1..comptime!(ProductionScale::MAX_DOUBLINGS + 1) {
                bonus += select(
                    plots >= 1u32 << level,
                    comptime!(ProductionScale::BONUS_PER_DOUBLING),
                    0u32,
                );
            }
            let whole = divide(output, POLICY_SCALE);
            let fraction = minus(output, times(whole, POLICY_SCALE).record(control));
            let carried = ledger.number(Field::ScaleRemainder, actor);
            let fractional = fraction.extract(LOW_WORD) * bonus + carried;
            let extra = plus(
                times(whole, bonus).record(control),
                ticks(fractional / POLICY_SCALE, 0),
            )
            .record(control);
            let scaled = plus(output, extra).record(control);
            ledger.set_number(Field::ScaleRemainder, actor, fractional % POLICY_SCALE);
            scaled
        } else {
            output
        }
    }

    fn initialize(&self, economy: &mut EconomyView<'_>) {
        let actor = self.actor;
        let config = economy.ledger.config;
        let current = economy.ledger.number(Field::PropertyRegion, actor);
        let mut selected = current;
        for region in 0..region_count(config) {
            selected = select(
                current == 0 && contains(&economy.actors, config, region, actor),
                region + 1,
                selected,
            );
        }
        economy
            .ledger
            .set_number(Field::PropertyRegion, actor, selected);
        let usage = self.usage(&*economy);
        economy.ledger.set_code(actor, usage);
        let kind = economy.actors.kind(actor);
        let status = economy.ledger.code::<EnterpriseState>(actor);
        let abandoned = select(
            kind.is_household(),
            economy.ledger.number(Field::EstateSettled, actor) > 0,
            status.at_least(EnterpriseState::Liquidating),
        );
        if abandoned && self.has_construction_project(&economy.ledger) {
            economy.ledger.set_number(Field::RequestedPlots, actor, 0);
            economy.ledger.set_number(Field::ReservedPlots, actor, 0);
            economy
                .ledger
                .set_number(Field::ConstructionRemaining, actor, 0);
            economy.ledger.set_number(Field::RequestedWork, actor, 0);
            economy
                .ledger
                .set_number(Field::ConstructionDaysRemaining, actor, 0);
            economy
                .ledger
                .set_code(actor, Code::<ProjectStatus>::of(ProjectStatus::Cancelled));
        }
    }

    fn usage(&self, economy: &EconomyView<'_>) -> Code<PropertyUse> {
        let actor = self.actor;
        let kind = economy.actors.kind(actor);
        let natural = comptime!(
            Good::ALL
                .into_iter()
                .filter(|good| good.kind() == bad_econ_domain::GoodKind::Natural)
                .fold(0u32, |mask, good| mask | (1 << good as u32))
        );
        let usage = Code::<PropertyUse>::select(
            natural & (1u32 << kind.bits()) != 0,
            Code::<PropertyUse>::of(PropertyUse::Farm),
            Code::<PropertyUse>::of(PropertyUse::Factory),
        );
        let distributor = crate::firms::merchant(&economy.ledger, actor);
        let usage = Code::<PropertyUse>::select(
            distributor,
            Code::<PropertyUse>::of(PropertyUse::Store),
            usage,
        );
        Code::<PropertyUse>::select(
            kind.is_household() || kind.produces(Good::Housing),
            Code::<PropertyUse>::of(PropertyUse::Housing),
            usage,
        )
    }

    pub fn has_construction_project(&self, ledger: &Ledger<'_>) -> bool {
        let status = ledger.code::<ProjectStatus>(self.actor);
        status.is(ProjectStatus::Requested) || status.is(ProjectStatus::Building)
    }

    pub(crate) fn request_construction(&self, economy: &mut EconomyView<'_>) {
        self.extend_construction(economy, 1, comptime!(CONSTRUCTION_WORK_PER_PLOT));
    }

    pub(crate) fn extend_construction(&self, economy: &mut EconomyView<'_>, plots: u32, work: u32) {
        let actor = self.actor;
        let days = self.construction_days(&*economy);
        let active = self.has_construction_project(&economy.ledger);
        let ledger = &mut economy.ledger;
        let left = select(
            active,
            ledger.number(Field::ConstructionDaysRemaining, actor),
            days,
        );
        ledger.set_number(Field::ConstructionDaysRemaining, actor, left);
        match comptime!(ledger.config.property) {
            PropertyModel::Regional => {
                let requested = ledger.number(Field::RequestedPlots, actor);
                let pending = ledger.number(Field::RequestedWork, actor);
                ledger.set_number(Field::RequestedPlots, actor, requested + plots);
                ledger.set_number(Field::RequestedWork, actor, pending + work);
                let status = Code::<ProjectStatus>::select(
                    active,
                    ledger.code::<ProjectStatus>(actor),
                    Code::<ProjectStatus>::of(ProjectStatus::Requested),
                );
                ledger.set_code(actor, status);
            }
            PropertyModel::Implicit => {
                let remaining = select(
                    active,
                    ledger.number(Field::ConstructionRemaining, actor),
                    0,
                );
                ledger.set_number(Field::ConstructionRemaining, actor, remaining + work);
                ledger.set_code(actor, Code::<ProjectStatus>::of(ProjectStatus::Building));
            }
        }
    }

    fn construction_days(&self, economy: &EconomyView<'_>) -> u32 {
        let usage = self.usage(economy);
        let days = select(
            usage.is(PropertyUse::Factory),
            comptime!(PropertyUse::Factory.construction_days()),
            comptime!(PropertyUse::Store.construction_days()),
        );
        let days = select(
            usage.is(PropertyUse::Farm),
            comptime!(PropertyUse::Farm.construction_days()),
            days,
        );
        select(
            usage.is(PropertyUse::Housing),
            comptime!(PropertyUse::Housing.construction_days()),
            days,
        )
    }

    pub fn authorized(&self, ledger: &Ledger<'_>, owner: u32) -> bool {
        let config = ledger.config;
        let mut allowed = true;
        if comptime!(config.property == PropertyModel::Regional) {
            let region = ledger.number(Field::PropertyRegion, self.actor);
            allowed = false;
            if region > 0 {
                allowed = property_region(config, region - 1)
                    .number(PropertyRegionRecord::LANDOWNER)
                    == owner;
            }
        }
        allowed
    }

    fn reserve(&self, ledger: &mut Ledger<'_>, available: Ticks) -> Ticks {
        let actor = self.actor;
        let mut free = available;
        let requested = ledger.value(Field::RequestedPlots, actor);
        if !equal(requested, zero()) && !lt(free, requested) {
            free = minus(free, requested);
            let reserved = ledger.number(Field::ReservedPlots, actor);
            let remaining = ledger.number(Field::ConstructionRemaining, actor);
            let work = ledger.number(Field::RequestedWork, actor);
            ledger.set_number(
                Field::ReservedPlots,
                actor,
                reserved + requested.extract(LOW_WORD),
            );
            ledger.set_number(Field::ConstructionRemaining, actor, remaining + work);
            ledger.set_number(Field::RequestedPlots, actor, 0);
            ledger.set_number(Field::RequestedWork, actor, 0);
            ledger.set_code(actor, Code::<ProjectStatus>::of(ProjectStatus::Building));
        }
        free
    }

    fn allocate(&self, ledger: &mut Ledger<'_>, control: &mut [u32], free: Ticks) -> Ticks {
        let actor = self.actor;
        let plots = ledger.value(Field::LandPlots, actor);
        let settled = ledger.number(Field::EstateSettled, actor);
        let retained = select(!lt(free, plots) && settled == 0, plots, zero());
        let lost = select(settled == 0, minus(plots, retained), zero());
        ledger.set(Field::LandPlots, actor, retained);
        ledger.increase(control, Field::DisplacedPlots, actor, lost);
        let work = ledger.value(Field::CropWork, actor);
        ledger.set(
            Field::CropWork,
            actor,
            select(equal(retained, zero()), zero(), work),
        );
        if !equal(lost, zero()) {
            self.discard_grain(ledger, control);
        }
        minus(free, retained)
    }

    pub fn construction_due(&self, ledger: &Ledger<'_>) -> Ticks {
        let actor = self.actor;
        select(
            self.building(ledger),
            ledger.value(Field::ConstructionRemaining, actor),
            zero(),
        )
    }

    fn building(&self, ledger: &Ledger<'_>) -> bool {
        let actor = self.actor;
        ledger
            .code::<ProjectStatus>(actor)
            .is(ProjectStatus::Building)
            && ledger
                .code::<EnterpriseState>(actor)
                .before(EnterpriseState::Liquidating)
    }

    pub fn construct(&self, economy: &mut EconomyView<'_>, control: &mut [u32]) {
        let actor = self.actor;
        if economy.actors.kind(actor).produces(Good::Housing) {
            landlords::maintain(&mut economy.ledger, control, actor);
        }
        premises::maintain(economy, control, actor);
        self.install_machines(economy, control);
        let stock = economy.ledger.value(Field::Construction, actor);
        let work = if self.building(&economy.ledger) {
            self.advance_construction(economy, control, stock)
        } else {
            zero()
        };
        let unused = minus(stock, work);
        if !equal(unused, zero()) {
            economy.ledger.consume_final(
                control,
                good_word(Good::Construction),
                actor,
                unused,
                unused,
            );
        }
    }

    fn install_machines(&self, economy: &mut EconomyView<'_>, control: &mut [u32]) {
        let actor = self.actor;
        let shortfall = crate::firms::machine_shortfall(&*economy, actor);
        let stock = economy.ledger.value(Field::Tools, actor);
        let installed = minimum(stock, ticks(shortfall, 0));
        if !equal(installed, zero()) {
            economy
                .ledger
                .use_input(control, good_word(Good::Tools), actor, stock, installed);
            let fitted = economy.ledger.number(Field::InstalledTools, actor);
            economy.ledger.set_number(
                Field::InstalledTools,
                actor,
                fitted + installed.extract(LOW_WORD),
            );
        }
    }

    fn advance_construction(
        &self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        stock: Ticks,
    ) -> Ticks {
        let actor = self.actor;
        let equipped = crate::firms::machine_shortfall(&*economy, actor) == 0;
        let ledger = &mut economy.ledger;
        let remaining = ledger.value(Field::ConstructionRemaining, actor);
        let work = minimum(stock, remaining);
        if !equal(work, zero()) {
            ledger.use_input(control, good_word(Good::Construction), actor, stock, work);
            ledger.set(Field::ConstructionRemaining, actor, minus(remaining, work));
            ledger.increase(control, Field::InstalledCapital, actor, work);
        }
        let days = max(ledger.number(Field::ConstructionDaysRemaining, actor), 1) - 1;
        ledger.set_number(Field::ConstructionDaysRemaining, actor, days);
        if days == 0 && equal(work, remaining) && equipped {
            self.finish_construction(economy, control);
        }
        work
    }

    fn finish_construction(&self, economy: &mut EconomyView<'_>, control: &mut [u32]) {
        let actor = self.actor;
        let days = self.construction_days(&*economy);
        let ledger = &mut economy.ledger;
        let plots = ledger.value(Field::OccupiedPlots, actor);
        let built = ledger.value(Field::ReservedPlots, actor);
        let firm = !economy.actors.kind(actor).is_household();
        let workers = ledger.number(Field::WorkersPerPlot, actor);
        let developed = plus(plots, built).record(control);
        let target = times(developed, workers).record(control);
        let capacity = economy.actors.capacity(actor);
        let regional = comptime!(ledger.config.property == PropertyModel::Regional);
        let expansion = select(
            firm && regional,
            positive(target, ticks(capacity, 0)),
            zero(),
        );
        ledger.increase(control, Field::PendingCapacity, actor, expansion);
        ledger.set(Field::OccupiedPlots, actor, developed);
        ledger.set_number(Field::ReservedPlots, actor, 0);
        let pending = ledger.number(Field::RequestedPlots, actor) > 0;
        ledger.set_number(
            Field::ConstructionDaysRemaining,
            actor,
            select(pending, days, 0),
        );
        ledger.set_code(
            actor,
            Code::<ProjectStatus>::select(
                pending,
                Code::<ProjectStatus>::of(ProjectStatus::Requested),
                Code::<ProjectStatus>::of(ProjectStatus::Completed),
            ),
        );
        let enterprise = ledger.code::<EnterpriseState>(actor);
        ledger.set_code(
            actor,
            Code::<EnterpriseState>::select(
                firm && enterprise.is(EnterpriseState::Forming),
                Code::<EnterpriseState>::of(EnterpriseState::Operating),
                enterprise,
            ),
        );
    }
}
