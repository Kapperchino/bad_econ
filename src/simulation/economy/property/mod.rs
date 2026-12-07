use crate::simulation::system::{Kernel, Partitioning, Tiling};
pub(in crate::simulation) mod landlords;
pub(in crate::simulation) mod rent;

use crate::domain::{
    Economy,
    codes::word_codes,
    enterprise::EnterpriseModel,
    food::WheatHusbandry,
    industry::ProductionScale,
    property::{CONSTRUCTION_WORK_PER_PLOT, ProjectStatus, PropertyUse},
};
use crate::simulation::DeviceEconomy;
use crate::simulation::economy::*;
use crate::simulation::parallel::search::{
    Midpoint, SortedProbe, SortedProbeExpand, partition_point,
};
use crate::simulation::storage::rows::{RecordView, word_layout};
use burn_wgpu::CubeTensor;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum PropertyStage {
    Initialize,
    Allocate,
    Construct,
    Consolidate,
}

const CONSOLIDATION_WORKGROUP: usize = 256;

word_codes! {
    #[derive(Clone, Copy)]
    enum ConsolidationState {
        Ineligible = 0,
        Building = 1,
        Ready = 2,
    }
}

word_layout!(
    pub(in crate::simulation) struct PropertyRegionRecord {
        lower_x: u32 => LOWER_X,
        lower_y: u32 => LOWER_Y,
        upper_x: u32 => UPPER_X,
        upper_y: u32 => UPPER_Y,
        plots: u32 => PLOTS,
        landowner: u32 => LANDOWNER,
    }
);

#[derive(CubeType, CubeLaunch)]
struct PropertyInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    spatial: Box<[u32]>,
    config: EconomySettings,
    control: Box<[u32]>,
    #[cube(comptime)]
    stage: PropertyStage,
}

#[derive(CubeType)]
struct PropertyTiles {
    state: Words,
    actors: ActorTable,
    spatial: Words,
    config: EconomyConfig,
    control: Box<[u32]>,
    #[cube(comptime)]
    stage: PropertyStage,
}

#[cube]
impl PropertyTiles {
    fn of(input: PropertyInput) -> PropertyTiles {
        PropertyTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            spatial: Words::buffer(&input.spatial),
            config: EconomyConfig::of(input.config),
            control: input.control,
            stage: comptime!(input.stage),
        }
    }
}

struct PropertySystem;

#[cube]
impl Kernel for PropertySystem {
    type Input = PropertyInput;

    fn execute(input: PropertyInput, space: &Partitioning) {
        let mut input = PropertyTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
                match comptime!(input.stage) {
                    PropertyStage::Initialize => {
                        PropertySite::new(members.item).initialize(&mut economy)
                    }
                    PropertyStage::Allocate => {
                        allocate(&mut economy, &mut input.control, members.item)
                    }
                    PropertyStage::Construct => {
                        PropertySite::new(members.item).construct(&mut economy, &mut input.control)
                    }
                    PropertyStage::Consolidate => {
                        consolidate(&mut economy, &input.spatial, &mut input.control, &members)
                    }
                }
            }
        }
    }
}

pub(in crate::simulation) fn launch(
    DeviceEconomy {
        device,
        state,
        actors,
        config,
    }: DeviceEconomy<'_>,
    spatial: &CubeTensor,
    control: &CubeTensor,
    phase: Phase,
) {
    let stages: &[PropertyStage] = match (config.property_mode, phase) {
        (Feature::Enabled, Phase::Opening) => &[PropertyStage::Initialize, PropertyStage::Allocate],
        (_, Phase::PhysicalClose) => &[PropertyStage::Construct],
        _ => &[],
    };
    let consolidation = match (
        config.property_mode,
        phase,
        config.economy,
        config.home_mode,
    ) {
        (Feature::Disabled, Phase::AccountsDecisions, Economy::Industrial, Feature::Enabled) => {
            Some(PropertyStage::Consolidate)
        }
        _ => None,
    };
    for stage in stages.iter().copied().chain(consolidation) {
        let count = match stage {
            PropertyStage::Allocate => {
                config.property_regions.meta.num_elements() / PropertyRegionRecord::WORDS
            }
            PropertyStage::Consolidate => 1,
            _ => config.actors as usize,
        };
        let workgroup = match stage {
            PropertyStage::Consolidate => CONSOLIDATION_WORKGROUP as u32,
            _ => device.workgroup,
        };
        PropertySystem::launch_tiled(device, Tiling::whole(ITEMS, count, workgroup), |_| {
            PropertyInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                spatial: spatial.buffer_arg(),
                config: config.launch(),
                control: control.buffer_arg(),
                stage,
            }
        });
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
    let labor_efficient = if comptime!(config.commercial_wheat == WheatHusbandry::NorfolkFourCourse)
        && config.home.harvest_days < 365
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
    let farms = config.grain_farms.len() as u32 - 1;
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
        partition_point::<MemberBefore>(
            &probe,
            spatial.get(cell),
            spatial.get(cell + 1),
            comptime!(Midpoint::Offset),
        )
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
fn property_region<'a>(config: &'a EconomyConfig, region: usize) -> RecordView {
    RecordView::at(
        &config.property_regions,
        region * PropertyRegionRecord::WORDS,
    )
}

#[cube]
fn region_count(config: &EconomyConfig) -> u32 {
    config.property_regions.len() as u32 / comptime!(PropertyRegionRecord::WORDS as u32)
}

#[cube]
fn contains(actors: &ActorTable, config: &EconomyConfig, region: u32, actor: u32) -> bool {
    let bounds = property_region(config, region as usize);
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
            property_region(config, region as usize).number(PropertyRegionRecord::PLOTS),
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
pub(in crate::simulation) struct PropertySite {
    actor: u32,
}

#[cube]
impl PropertySite {
    pub fn new(actor: u32) -> Self {
        PropertySite { actor }
    }

    pub(in crate::simulation::economy) fn consume(
        &self,
        ledger: &mut Ledger<'_>,
        control: &mut [u32],
        good: u32,
        amount: Ticks,
    ) {
        let actor = self.actor;
        let stock = ledger.good_value(GoodAccount::Inventory, good, actor);
        ledger.use_input(control, good, actor, stock, amount);
    }

    fn discard_grain(&self, ledger: &mut Ledger<'_>, control: &mut [u32]) {
        let grain = ledger.value(Field::Grain, self.actor);
        self.consume(ledger, control, good_word(Good::Grain), grain);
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
            let whole = divide(output, 1000);
            let fraction = minus(output, times(whole, 1000).record(control));
            let carried = ledger.number(Field::ScaleRemainder, actor);
            let fractional = fraction.extract(LOW_WORD) * bonus + carried;
            let extra = plus(
                times(whole, bonus).record(control),
                ticks(fractional / 1000, 0),
            )
            .record(control);
            let scaled = plus(output, extra).record(control);
            ledger.set_number(Field::ScaleRemainder, actor, fractional % 1000);
            scaled
        } else {
            output
        }
    }

    fn initialize(&self, economy: &mut EconomyView<'_>) {
        let actor = self.actor;
        let config = economy.ledger.config;
        if actor < config.actors {
            let current = economy.ledger.number(Field::PropertyRegion, actor);
            let mut selected = current;
            for region in 0..config.property_regions.len() / PropertyRegionRecord::WORDS as u32 {
                selected = select(
                    current == 0 && contains(&economy.actors, config, region as u32, actor),
                    region as u32 + 1,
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
                economy
                    .ledger
                    .set_number(Field::ConstructionDaysRemaining, actor, 0);
                economy
                    .ledger
                    .set_code(actor, Code::<ProjectStatus>::of(ProjectStatus::Cancelled));
            }
        }
    }

    fn usage(&self, economy: &EconomyView<'_>) -> Code<PropertyUse> {
        let actor = self.actor;
        let kind = economy.actors.kind(actor);
        let natural = comptime!(
            Good::ALL
                .into_iter()
                .filter(|good| good.kind() == crate::domain::GoodKind::Natural)
                .fold(0u32, |mask, good| mask | (1 << good as u32))
        );
        let usage = Code::<PropertyUse>::select(
            natural & (1u32 << kind.bits()) != 0,
            Code::<PropertyUse>::of(PropertyUse::Farm),
            Code::<PropertyUse>::of(PropertyUse::Factory),
        );
        let distributor = pricing::merchant(&economy.ledger, actor);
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

    pub(in crate::simulation::economy) fn request_construction(
        &self,
        economy: &mut EconomyView<'_>,
    ) {
        let actor = self.actor;
        let usage = self.usage(&*economy);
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
        let days = select(
            usage.is(PropertyUse::Housing),
            comptime!(PropertyUse::Housing.construction_days()),
            days,
        );
        let ledger = &mut economy.ledger;
        ledger.set_number(Field::ConstructionDaysRemaining, actor, days);
        ledger.set_number(
            Field::ConstructionRemaining,
            actor,
            comptime!(CONSTRUCTION_WORK_PER_PLOT),
        );
        let status = match comptime!(ledger.config.property_mode) {
            Feature::Enabled => {
                ledger.set_number(Field::RequestedPlots, actor, 1);
                Code::<ProjectStatus>::of(ProjectStatus::Requested)
            }
            Feature::Disabled => Code::<ProjectStatus>::of(ProjectStatus::Building),
        };
        ledger.set_code(actor, status);
    }

    pub fn authorized(&self, ledger: &Ledger<'_>, owner: u32) -> bool {
        let config = ledger.config;
        let mut allowed = true;
        if comptime!(config.property_mode == Feature::Enabled) {
            let region = ledger.number(Field::PropertyRegion, self.actor);
            allowed = false;
            if region > 0 {
                allowed = property_region(config, region as usize - 1)
                    .number(PropertyRegionRecord::LANDOWNER)
                    == owner;
            }
        }
        allowed
    }

    fn reserve(&self, ledger: &mut Ledger<'_>, available: Ticks) -> Ticks {
        let actor = self.actor;
        let mut free = available;
        let status = ledger.code::<ProjectStatus>(actor);
        let requested = ledger.value(Field::RequestedPlots, actor);
        if status.is(ProjectStatus::Requested) && !lt(free, requested) {
            free = minus(free, requested);
            ledger.set(Field::ReservedPlots, actor, requested);
            ledger.set_number(Field::RequestedPlots, actor, 0);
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

    pub(in crate::simulation::economy) fn construction_due(&self, ledger: &Ledger<'_>) -> Ticks {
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

    fn construct(&self, economy: &mut EconomyView<'_>, control: &mut [u32]) {
        let actor = self.actor;
        let config = economy.ledger.config;
        if actor < config.actors {
            if economy.actors.kind(actor).produces(Good::Housing) {
                landlords::maintain(&mut economy.ledger, control, actor);
            }
            let stock = economy.ledger.value(Field::Construction, actor);
            let work = if self.building(&economy.ledger) {
                self.advance_construction(economy, control, stock)
            } else {
                zero()
            };
            let unused = minus(stock, work);
            if !equal(unused, zero()) {
                economy.ledger.set(Field::Construction, actor, zero());
                economy.ledger.increase_good(
                    control,
                    GoodAccount::Consumption,
                    good_word(Good::Construction),
                    actor,
                    unused,
                );
            }
        }
    }

    fn advance_construction(
        &self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        stock: Ticks,
    ) -> Ticks {
        let actor = self.actor;
        let ledger = &mut economy.ledger;
        let remaining = ledger.value(Field::ConstructionRemaining, actor);
        let work = minimum(stock, remaining);
        if !equal(work, zero()) {
            self.consume(ledger, control, good_word(Good::Construction), work);
            ledger.set(Field::ConstructionRemaining, actor, minus(remaining, work));
            ledger.increase(control, Field::InstalledCapital, actor, work);
        }
        let days = max(ledger.number(Field::ConstructionDaysRemaining, actor), 1) - 1;
        ledger.set_number(Field::ConstructionDaysRemaining, actor, days);
        if days == 0 && equal(work, remaining) {
            self.finish_construction(economy, control);
        }
        work
    }

    fn finish_construction(&self, economy: &mut EconomyView<'_>, control: &mut [u32]) {
        let actor = self.actor;
        let ledger = &mut economy.ledger;
        let plots = ledger.value(Field::OccupiedPlots, actor);
        let built = ledger.value(Field::ReservedPlots, actor);
        let firm = !economy.actors.kind(actor).is_household();
        let workers = ledger.number(Field::WorkersPerPlot, actor);
        let developed = plus(plots, built).record(control);
        let target = times(developed, workers).record(control);
        let capacity = economy.actors.capacity(actor);
        let expansion = select(firm, positive(target, ticks(capacity, 0)), zero());
        ledger.increase(control, Field::PendingCapacity, actor, expansion);
        ledger.set(Field::OccupiedPlots, actor, developed);
        ledger.set_number(Field::ReservedPlots, actor, 0);
        ledger.set_code(actor, Code::<ProjectStatus>::of(ProjectStatus::Completed));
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
