use crate::simulation::capabilities::PlaneProfile;
use crate::simulation::economy::*;
use crate::simulation::gpu::device::MAX_WORKGROUP_SIZE;
use crate::simulation::system::{Kernel, Partitioning, Tiling};
use crate::simulation::{Device, DeviceEconomy};
use anyhow::Result;
use burn_wgpu::CubeTensor;
mod metrics;
pub(in crate::simulation) use metrics::AuditBuffers;

pub(in crate::simulation) const TILE_ACTORS: usize = 4096;

fn dispatch(width: u32, groups: usize, tasks: usize) -> Tiling {
    Tiling::whole(ITEMS, groups * width as usize, width).lanes(tasks as u32)
}

pub(in crate::simulation) struct AuditInput<'a> {
    pub economy: DeviceEconomy<'a>,
    pub spatial: &'a CubeTensor,
    pub partials: &'a CubeTensor,
    pub summary: &'a CubeTensor,
    pub control: &'a CubeTensor,
    pub ring_mask: Option<&'a CubeTensor>,
    pub rings: RingValidation<'a>,
}

pub(in crate::simulation) enum RingValidation<'a> {
    All,
    Occupied,
    Unchanged,
    Selected(&'a CubeTensor),
    Changed {
        entries: &'a CubeTensor,
        settlements: &'a CubeTensor,
    },
}

#[derive(Debug)]
pub(in crate::simulation) enum RegistryObservation {
    Existing,
    Updated,
}

impl RegistryObservation {
    pub(in crate::simulation) fn new(
        records: &[crate::simulation::registry::records::PendingRecord],
        settlement: Option<&crate::simulation::registry::settlement::SettlementBatch>,
    ) -> Self {
        match (
            settlement,
            records.iter().all(|record| {
                matches!(
                    record.request.kind(),
                    Some(
                        crate::simulation::registry::request::RequestKind::Produce
                            | crate::simulation::registry::request::RequestKind::Estate
                            | crate::simulation::registry::request::RequestKind::Expand
                    )
                )
            }),
        ) {
            (None, true) => Self::Existing,
            _ => Self::Updated,
        }
    }
}

impl AuditInput<'_> {
    fn check_actors(&self) {
        let DeviceEconomy {
            device,
            state,
            actors,
            config,
        } = self.economy;
        let count = actors.meta.num_elements() / ActorLayout::WORDS;
        let ring_tracking = match self.ring_mask {
            Some(_) => RingTracking::Observed,
            None => RingTracking::Untracked,
        };
        let actor_ring_tracking = match (
            config.ring_occupancy_mode(),
            &self.rings,
            ring_tracking,
            device.capabilities.plane_profile(config.state_stride),
        ) {
            (
                Feature::Enabled,
                RingValidation::Occupied,
                RingTracking::Observed,
                PlaneProfile::Wide,
            ) => RingTracking::ObservedOccupiedPlane,
            (
                _,
                RingValidation::All | RingValidation::Occupied,
                RingTracking::Observed,
                PlaneProfile::Wide,
            ) => RingTracking::ObservedPlane,
            _ => ring_tracking,
        };
        if let (RingValidation::All | RingValidation::Occupied, Some(mask)) =
            (&self.rings, self.ring_mask)
        {
            crate::simulation::runtime::snapshot::reset_ring_mask(
                device,
                mask,
                crate::simulation::runtime::snapshot::RingMaskState::Empty,
            );
        }
        let ring_mask = self.ring_mask.unwrap_or(self.control);
        let validation_workgroup = 128;
        let groups = count.div_ceil(validation_workgroup as usize);
        let histograms = device.empty((groups * HISTOGRAM_BINS as usize).max(1));
        let (tasks, ring_seeding) = match self.rings {
            RingValidation::All | RingValidation::Occupied => {
                (Good::COUNT + 1, RingSeeding::Seeded)
            }
            RingValidation::Unchanged
            | RingValidation::Selected(_)
            | RingValidation::Changed { .. } => (1, RingSeeding::Skipped),
        };
        ActorValidation::launch_tiled(
            device,
            dispatch(validation_workgroup, groups, tasks),
            |_| ValidationInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                config: config.launch(),
                tables: config.tables(),
                control: self.control.buffer_arg(),
                ring_mask: ring_mask.buffer_arg(),
                histograms: histograms.buffer_arg(),
                ring_tracking: actor_ring_tracking,
                ring_seeding,
            },
        );
        HistogramTotals::launch_tiled(
            device,
            Tiling::whole(
                ITEMS,
                HISTOGRAM_BINS as usize * device.workgroup as usize,
                device.workgroup,
            ),
            |_| HistogramInputLaunch {
                rows: histograms.buffer_arg(),
                control: self.control.buffer_arg(),
                groups: groups as u32,
            },
        );
        let selected = |indices: &CubeTensor| {
            SelectedValidation::launch_tiled(
                device,
                dispatch(
                    device.workgroup,
                    indices
                        .meta
                        .num_elements()
                        .div_ceil(device.workgroup as usize),
                    Good::COUNT,
                ),
                |_| SelectedValidationInputLaunch {
                    state: state.buffer_arg(),
                    indices: indices.buffer_arg(),
                    config: config.launch(),
                    tables: config.tables(),
                    control: self.control.buffer_arg(),
                    ring_mask: ring_mask.buffer_arg(),
                    ring_tracking,
                    ring_seeding: RingSeeding::Seeded,
                },
            );
        };
        match self.rings {
            RingValidation::Selected(indices) => selected(indices),
            RingValidation::Changed {
                entries,
                settlements,
            } => {
                selected(entries);
                selected(settlements);
            }
            _ => (),
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ValidationInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    control: Box<[u32]>,
    ring_mask: Box<[u32]>,
    histograms: Box<[u32]>,
    #[cube(comptime)]
    ring_tracking: RingTracking,
    #[cube(comptime)]
    ring_seeding: RingSeeding,
}

#[derive(CubeType)]
struct ValidationTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    control: Box<[u32]>,
    ring_mask: Box<[u32]>,
    histograms: Words,
    #[cube(comptime)]
    ring_tracking: RingTracking,
    #[cube(comptime)]
    ring_seeding: RingSeeding,
}

#[cube]
impl ValidationTiles {
    fn of(input: ValidationInput) -> ValidationTiles {
        ValidationTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            control: input.control,
            ring_mask: input.ring_mask,
            histograms: Words::buffer(&input.histograms),
            ring_tracking: comptime!(input.ring_tracking),
            ring_seeding: comptime!(input.ring_seeding),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RingSeeding {
    Seeded,
    Skipped,
}

impl RingSeeding {
    fn seeds(self, tracking: RingTracking, occupancy: Feature) -> bool {
        self == Self::Seeded
            && tracking != RingTracking::ObservedOccupiedPlane
            && occupancy == Feature::Enabled
    }
}

const HISTOGRAM_BINS: u32 = (SummaryLayout::WEALTH_BINS + SummaryLayout::REGIONS) as u32;

#[derive(CubeType, CubeLaunch)]
struct HistogramInput {
    rows: Box<[u32]>,
    control: Box<[u32]>,
    groups: u32,
}

struct HistogramTotals;

#[cube]
impl Kernel for HistogramTotals {
    type Input = HistogramInput;

    fn execute(mut input: HistogramInput, space: &Partitioning) {
        let rows = Words::buffer(&input.rows);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let bin = members.group;
                let mut total = 0u32;
                let mut row = members.unit;
                while row < input.groups {
                    total += rows.get(row * HISTOGRAM_BINS + bin);
                    row += members.width;
                }
                let total = parallel::reduce::<u32>(total, comptime!(Reduction::Sum), &members);
                if members.unit == 0 && bin < HISTOGRAM_BINS {
                    let target = histogram_word(bin) as usize;
                    input.control[target] += total;
                }
            }
        }
    }
}

#[cube]
fn histogram_word(bin: u32) -> u32 {
    select(
        bin < SummaryLayout::WEALTH_BINS as u32,
        SummaryLayout::WEALTH_START as u32 + bin,
        SummaryLayout::REGIONS_START as u32 + bin - SummaryLayout::WEALTH_BINS as u32,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RingTracking {
    Untracked,
    Observed,
    ObservedPlane,
    ObservedOccupiedPlane,
}

impl RingTracking {
    fn uses_plane(self) -> bool {
        matches!(self, Self::ObservedPlane | Self::ObservedOccupiedPlane)
    }
}

struct ActorValidation;

#[derive(CubeType, CubeLaunch)]
struct SelectedValidationInput {
    state: Box<[u32]>,
    indices: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    control: Box<[u32]>,
    ring_mask: Box<[u32]>,
    #[cube(comptime)]
    ring_tracking: RingTracking,
    #[cube(comptime)]
    ring_seeding: RingSeeding,
}

#[derive(CubeType)]
struct SelectedValidationTiles {
    state: Words,
    indices: Words,
    config: EconomyConfig,
    tables: MarketTables,
    control: Box<[u32]>,
    ring_mask: Box<[u32]>,
    #[cube(comptime)]
    ring_tracking: RingTracking,
    #[cube(comptime)]
    ring_seeding: RingSeeding,
}

#[cube]
impl SelectedValidationTiles {
    fn of(input: SelectedValidationInput) -> SelectedValidationTiles {
        SelectedValidationTiles {
            state: Words::buffer(&input.state),
            indices: Words::buffer(&input.indices),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            control: input.control,
            ring_mask: input.ring_mask,
            ring_tracking: comptime!(input.ring_tracking),
            ring_seeding: comptime!(input.ring_seeding),
        }
    }
}

struct SelectedValidation;

#[cube]
impl Kernel for SelectedValidation {
    type Input = SelectedValidationInput;

    fn execute(input: SelectedValidationInput, space: &Partitioning) {
        let mut input = SelectedValidationTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let index = members.item;
                if index < input.indices.len() {
                    let audit = LedgerAudit::new(
                        &input.state,
                        &input.config,
                        comptime!(input.ring_tracking),
                        comptime!(input.ring_seeding),
                    );
                    let actor = input.indices.get(index);
                    let good = group.coord(LANES) as u32;
                    audit.validate_ring(
                        &mut input.control,
                        &mut input.ring_mask,
                        &input.tables,
                        actor,
                        good,
                        &members,
                    );
                    if good == 0 {
                        audit.seed_selected(&mut input.tables, actor);
                    }
                }
            }
        }
    }
}

#[cube]
impl Kernel for ActorValidation {
    type Input = ValidationInput;

    fn execute(input: ValidationInput, space: &Partitioning) {
        let mut input = ValidationTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let actors = input.actors.clone();
                let audit = LedgerAudit::new(
                    &input.state,
                    &input.config,
                    comptime!(input.ring_tracking),
                    comptime!(input.ring_seeding),
                );
                audit.validate_actors(
                    &mut input.control,
                    &mut input.ring_mask,
                    &mut input.tables,
                    &actors,
                    group.coord(LANES) as u32,
                    &mut input.histograms,
                    &members,
                );
            }
        }
    }
}

#[derive(CubeType)]
struct LedgerAudit<'a> {
    ledger: Ledger<'a>,
    #[cube(comptime)]
    tracking: RingTracking,
    #[cube(comptime)]
    seeding: RingSeeding,
}

#[derive(CubeType, Clone, Copy)]
struct HistogramEntry {
    bin: u32,
    count: u32,
}

#[cube]
impl HistogramEntry {
    fn empty() -> HistogramEntry {
        HistogramEntry {
            bin: HISTOGRAM_BINS,
            count: 0u32,
        }
    }
}

#[derive(CubeType)]
struct TransitTotal {
    amount: u64,
    overflow: bool,
}

#[cube]
impl TransitTotal {
    fn new() -> Self {
        TransitTotal {
            amount: 0,
            overflow: false,
        }
    }

    fn add(&mut self, amount: Ticks) {
        let sum = self.amount + native(amount);
        self.overflow |= sum < self.amount;
        self.amount = sum;
    }

    fn check(&self, held: Ticks, control: &mut [u32]) {
        let mut faults = KernelFaults::none();
        if self.overflow {
            faults.insert(KernelFaults::new(comptime!(
                FaultFlags::ARITHMETIC_OVERFLOW
            )));
        }
        if self.amount != native(held) {
            faults.insert(KernelFaults::new(comptime!(FaultFlags::TRANSIT_MISMATCH)));
        }
        faults.record(control);
    }
}

#[cube]
impl<'a> LedgerAudit<'a> {
    fn new(
        state: &'a Words,
        config: &'a EconomyConfig,
        #[comptime] tracking: RingTracking,
        #[comptime] seeding: RingSeeding,
    ) -> Self {
        LedgerAudit::<'a> {
            ledger: Ledger::new(state, config),
            tracking,
            seeding,
        }
    }

    fn transit_goods(&self, actor: u32) -> u32 {
        let mut goods = 0u32;
        for good in 0u32..Good::COUNT as u32 {
            let held = self
                .ledger
                .value_at(indexed_good_column(GoodAccount::Transit, good), actor);
            goods |= u32::cast_from(!equal(held, zero())) << good;
        }
        goods
    }

    fn seed_selected(&self, tables: &mut MarketTables, actor: u32) {
        let config = self.ledger.config;
        let valid = comptime!(!self.tracking.uses_plane()) || actor < config.actors;
        if comptime!(
            self.seeding
                .seeds(self.tracking, tables.ring_occupancy_mode)
        ) && valid
        {
            tables.mark_ring_goods(actor, self.transit_goods(actor));
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "CubeCL cannot bundle mutable buffers in a struct"
    )]
    fn validate_actors(
        &self,
        control: &mut [u32],
        ring_mask: &mut [u32],
        tables: &mut MarketTables,
        actors: &ActorTable,
        task: u32,
        rows: &mut Words,
        members: &Members,
    ) {
        let config = self.ledger.config;
        let actor = members.item;
        match task {
            0 => {
                self.validate_actor(control, tables, actors, actor);
                self.household_histograms(actors, rows, actor, members);
            }
            _ => match comptime!(self.tracking) {
                RingTracking::ObservedPlane | RingTracking::ObservedOccupiedPlane => {
                    self.validate_ring(control, ring_mask, tables, actor, task - 1, members);
                }
                _ => {
                    if actor < config.actors {
                        self.validate_ring(control, ring_mask, tables, actor, task - 1, members);
                    }
                }
            },
        }
    }

    fn validate_ring(
        &self,
        control: &mut [u32],
        ring_mask: &mut [u32],
        tables: &MarketTables,
        actor: u32,
        good: u32,
        members: &Members,
    ) {
        let config = self.ledger.config;
        let valid = comptime!(!self.tracking.uses_plane()) || actor < config.actors;
        let mut held = zero();
        if valid {
            held = self
                .ledger
                .value_at(indexed_good_column(GoodAccount::Transit, good), actor);
        }
        let scan = match comptime!(self.tracking) {
            RingTracking::ObservedOccupiedPlane => {
                let mut present = false;
                if valid {
                    present = tables.ring_occupied(actor, good);
                }
                plane_any(present)
            }
            _ => true,
        };
        let mut total = TransitTotal::new();
        if scan {
            for slot in 0u32..config.ring {
                let field = config.delivery_column(good, slot);
                let mut waiting = zero();
                let mut amount = zero();
                if valid {
                    amount = self.ledger.value_at(field, actor);
                    waiting = self.ledger.value_at(config.waiting_column(field), actor);
                }
                self.mark_transit(ring_mask, actor, field, amount, members);
                self.mark_transit(
                    ring_mask,
                    actor,
                    config.waiting_column(field),
                    waiting,
                    members,
                );
                total.add(amount);
                total.add(waiting);
            }
        }
        total.check(held, control);
    }

    #[allow(
        clippy::manual_is_multiple_of,
        reason = "CubeCL lowers explicit integer remainder"
    )]
    fn mark_transit(
        &self,
        ring_mask: &mut [u32],
        actor: u32,
        field: u32,
        amount: Ticks,
        members: &Members,
    ) {
        let config = self.ledger.config;
        let block = (field * config.state_stride + actor) * 2
            / crate::simulation::runtime::snapshot::SNAPSHOT_BLOCK_WORDS as u32;
        match comptime!(self.tracking) {
            RingTracking::ObservedPlane | RingTracking::ObservedOccupiedPlane => {
                let present = plane_any(!equal(amount, zero()));
                if present && members.unit % 32 == 0 {
                    ring_mask[block as usize] = 1;
                }
            }
            RingTracking::Observed => {
                if !equal(amount, zero()) {
                    ring_mask[block as usize] = 1;
                }
            }
            RingTracking::Untracked => (),
        }
    }

    fn validate_actor(
        &self,
        control: &mut [u32],
        tables: &mut MarketTables,
        actors: &ActorTable,
        actor: u32,
    ) {
        let config = self.ledger.config;
        if actor < config.actors {
            let payroll_reserve = self.ledger.value(Field::PayrollReserve, actor);
            let tax = self.ledger.value(Field::TaxTreasury, actor);
            let charge = self.ledger.value(Field::ChargeTreasury, actor);
            if comptime!(config.payroll == Feature::Enabled) {
                let accrued = PayrollAccrual::new(
                    self.ledger.value(Field::GrossIncome, actor),
                    employment::payroll_members(actors, config, actor),
                    config,
                    control,
                );
                if !equal(payroll_reserve, accrued.reserve)
                    || !equal(tax, accrued.tax)
                    || !equal(charge, accrued.charge)
                {
                    KernelFaults::new(comptime!(FaultFlags::PAYROLL_MISMATCH)).record(control);
                }
            }
            if !equal(self.ledger.value(Field::Escrow, actor), zero())
                || !equal(self.ledger.value(Field::Pipeline, actor), zero())
                || !equal(self.ledger.value(Field::Due, actor), zero())
            {
                KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
            }
            let mut transit = TransitTotal::new();
            for good in 0u32..Good::COUNT as u32 {
                transit.add(
                    self.ledger
                        .value_at(indexed_good_column(GoodAccount::Transit, good), actor),
                );
            }
            transit.check(self.ledger.value(Field::Transit, actor), control);
            if comptime!(
                self.seeding
                    .seeds(self.tracking, tables.ring_occupancy_mode)
            ) {
                tables.mark_ring_goods(actor, self.transit_goods(actor));
            }
        }
    }

    fn household_histograms(
        &self,
        actors: &ActorTable,
        rows: &mut Words,
        actor: u32,
        members: &Members,
    ) {
        let config = self.ledger.config;
        let lane = members.unit as usize;
        let mut wealth_bins = Shared::<[u32]>::new_slice(MAX_WORKGROUP_SIZE as usize);
        let mut wealth_counts = Shared::<[u32]>::new_slice(MAX_WORKGROUP_SIZE as usize);
        let mut region_bins = Shared::<[u32]>::new_slice(MAX_WORKGROUP_SIZE as usize);
        let mut region_counts = Shared::<[u32]>::new_slice(MAX_WORKGROUP_SIZE as usize);
        let mut wealth = HistogramEntry::empty();
        let mut region = HistogramEntry::empty();
        if actor < config.actors && actors.kind(actor).is_household() {
            let living = select(
                comptime!(config.cohorts == Feature::Enabled),
                self.ledger.number(Field::LivingMembers, actor),
                1,
            );
            wealth.bin = observation::wealth_bin::<Ledger>(&self.ledger, actor, living);
            wealth.count = living;
            let shortage = self.ledger.number(Field::Shortage, actor);
            if shortage > 0 {
                region.bin = SummaryLayout::WEALTH_BINS as u32
                    + observation::histogram_region(actors, config, actor);
                region.count = shortage;
            }
        }
        wealth_bins[lane] = wealth.bin;
        wealth_counts[lane] = wealth.count;
        region_bins[lane] = region.bin;
        region_counts[lane] = region.count;
        sync_cube();
        let mut index = members.unit;
        while index < HISTOGRAM_BINS {
            let mut total = 0u32;
            for other in 0..members.width {
                let unit = other as usize;
                total += select(wealth_bins[unit] == index, wealth_counts[unit], 0u32)
                    + select(region_bins[unit] == index, region_counts[unit], 0u32);
            }
            rows.set(members.group * HISTOGRAM_BINS + index, total);
            index += members.width;
        }
        sync_cube();
    }
}

#[cfg(test)]
mod tests;
