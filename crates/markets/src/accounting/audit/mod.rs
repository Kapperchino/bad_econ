use crate::*;
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_compute::capabilities::PlaneProfile;
use bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE;
use bad_econ_compute::system::{Partitioning, Tiling};
use bad_econ_core::{system, system::Config};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{Actor, Cash, actor},
};
use burn_wgpu::CubeTensor;
pub mod metrics;
pub use metrics::AuditBuffers;

pub(crate) const TILE_ACTORS: usize = 4096;

pub struct ObservationBuffers {
    pub summary: CubeTensor,
    pub audit: AuditBuffers,
}

pub fn dispatch(width: u32, groups: usize, tasks: usize) -> Tiling {
    Tiling::whole(ITEMS, groups * width as usize, width).lanes(tasks as u32)
}

pub struct AuditInput<'a> {
    pub host: &'a EconomyHost<'a>,
    pub spatial: &'a CubeTensor,
    pub partials: &'a CubeTensor,
    pub summary: &'a CubeTensor,
    pub ring_mask: Option<&'a CubeTensor>,
    pub rings: RingValidation<'a>,
}

pub enum RingValidation<'a> {
    All,
    Occupied,
    Unchanged,
    Selected(&'a CubeTensor),
    Changed {
        entries: &'a CubeTensor,
        settlements: &'a CubeTensor,
    },
}

impl AuditInput<'_> {
    fn check_actors(&self) {
        let host = self.host;
        let device = host.device();
        let config = host.config();
        let count = host.economy().actors.meta.num_elements() / ActorLayout::WORDS;
        let ring_tracking = match self.ring_mask {
            Some(_) => RingTracking::Observed,
            None => RingTracking::Untracked,
        };
        let actor_ring_tracking = match (
            config.ring_occupancy(),
            &self.rings,
            ring_tracking,
            device.capabilities.plane_profile(config.state_stride),
        ) {
            (
                RingOccupancy::Tracked,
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
            bad_econ_compute::gpu::snapshot::reset_ring_mask(
                device,
                mask,
                bad_econ_compute::gpu::snapshot::RingMaskState::Empty,
            );
        }
        let ring_mask = self.ring_mask.unwrap_or(&host.core().faults);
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
        host.dispatch::<_, ValidationInput>(
            audit_actor_ledgers,
            dispatch(validation_workgroup, groups, tasks),
            |_| ValidationInputLaunch {
                tables: config.tables(),
                ring_mask: ring_mask.buffer_arg(),
                histograms: histograms.buffer_arg(),
                ring_tracking: actor_ring_tracking,
                ring_seeding,
            },
        );
        host.dispatch::<_, HistogramInput>(
            total_household_histograms,
            Tiling::whole(
                ITEMS,
                HISTOGRAM_BINS as usize * device.workgroup() as usize,
                device.workgroup(),
            ),
            |_| HistogramInputLaunch {
                rows: histograms.buffer_arg(),
                groups: groups as u32,
            },
        );
        let selected = |indices: &CubeTensor| {
            host.dispatch::<_, SelectedValidationInput>(
                audit_selected_rings,
                dispatch(
                    device.workgroup(),
                    indices
                        .meta
                        .num_elements()
                        .div_ceil(device.workgroup() as usize),
                    Good::COUNT,
                ),
                |_| SelectedValidationInputLaunch {
                    indices: indices.buffer_arg(),
                    tables: config.tables(),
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
pub struct ValidationInput {
    pub tables: MarketTables,
    pub ring_mask: Box<[u32]>,
    pub histograms: Words,
    #[cube(comptime)]
    pub ring_tracking: RingTracking,
    #[cube(comptime)]
    pub ring_seeding: RingSeeding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RingSeeding {
    Seeded,
    Skipped,
}

impl RingSeeding {
    fn seeds(self, tracking: RingTracking, occupancy: RingOccupancy) -> bool {
        self == Self::Seeded
            && tracking != RingTracking::ObservedOccupiedPlane
            && occupancy == RingOccupancy::Tracked
    }
}

pub const HISTOGRAM_BINS: u32 = (SummaryLayout::WEALTH_BINS + SummaryLayout::REGIONS) as u32;

#[derive(CubeType, CubeLaunch)]
struct HistogramInput {
    rows: Words,
    groups: u32,
}

#[system(threads)]
fn total_household_histograms(
    mut control: Control,
    input: Config<HistogramInput>,
    members: Members,
) {
    let bin = members.group;
    let mut total = 0u32;
    let mut row = members.unit;
    while row < input.value.groups {
        total += input.value.rows.get(row * HISTOGRAM_BINS + bin);
        row += members.width;
    }
    let total = parallel::reduce::<u32>(total, comptime!(Reduction::Sum), &members);
    if members.unit == 0 && bin < HISTOGRAM_BINS {
        let target = histogram_word(bin) as usize;
        control.words[target] += total;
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
pub enum RingTracking {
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

#[derive(CubeType, CubeLaunch)]
pub struct SelectedValidationInput {
    pub indices: Words,
    pub tables: MarketTables,
    pub ring_mask: Box<[u32]>,
    #[cube(comptime)]
    pub ring_tracking: RingTracking,
    #[cube(comptime)]
    pub ring_seeding: RingSeeding,
}

#[system(raw)]
#[access(reads(
    Actor::awaiting_cartage,
    Actor::goods_transit,
    Actor::inventory,
    Actor::shipments
))]
pub fn audit_selected_rings(
    books: Books,
    mut control: Control,
    input: Config<SelectedValidationInput>,
    space: &Partitioning,
) {
    let mut input = input.value;
    for group in space {
        for unit in &group {
            let members = Members::of(space, &unit);
            let index = members.item;
            if index < input.indices.len() {
                let audit = LedgerAudit::new(
                    &books,
                    comptime!(input.ring_tracking),
                    comptime!(input.ring_seeding),
                );
                let actor = input.indices.get(index);
                let good = group.coord(LANES) as u32;
                audit.validate_ring(
                    &mut control.words,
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

#[system(raw)]
#[access(reads(
    Actor::awaiting_cartage,
    Actor::cash,
    Actor::charge_treasury,
    Actor::due,
    Actor::escrow,
    Actor::goods_transit,
    Actor::gross_income,
    Actor::inventory,
    Actor::living_members,
    Actor::payroll_reserve,
    Actor::pipeline,
    Actor::shipments,
    Actor::shortage,
    Actor::tax_treasury,
    Actor::transit
))]
pub fn audit_actor_ledgers(
    books: Books,
    mut control: Control,
    input: Config<ValidationInput>,
    space: &Partitioning,
) {
    let mut input = input.value;
    for group in space {
        for unit in &group {
            let members = Members::of(space, &unit);
            let audit = LedgerAudit::new(
                &books,
                comptime!(input.ring_tracking),
                comptime!(input.ring_seeding),
            );
            audit.validate_actors(
                &mut control.words,
                &mut input.ring_mask,
                &mut input.tables,
                &books.actors,
                group.coord(LANES) as u32,
                &mut input.histograms,
                &members,
            );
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
        books: &'a Books,
        #[comptime] tracking: RingTracking,
        #[comptime] seeding: RingSeeding,
    ) -> Self {
        LedgerAudit::<'a> {
            ledger: EconomyView::of(books).ledger,
            tracking,
            seeding,
        }
    }

    fn transit_goods(&self, actor: u32) -> u32 {
        let mut goods = 0u32;
        for good in 0u32..Good::COUNT as u32 {
            let held = self
                .ledger
                .value_at(LedgerField::indexed_good(self.ledger.config, GoodAccount::Transit, good), actor);
            goods |= u32::cast_from(!equal(held, zero())) << good;
        }
        goods
    }

    fn seed_selected(&self, tables: &mut MarketTables, actor: u32) {
        let config = self.ledger.config;
        let valid = comptime!(!self.tracking.uses_plane()) || actor < config.actors;
        if comptime!(self.seeding.seeds(self.tracking, tables.ring_occupancy)) && valid {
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
                .value_at(LedgerField::indexed_good(self.ledger.config, GoodAccount::Transit, good), actor);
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
                let waiting_field = config.waiting_column(good, slot);
                let mut waiting = zero();
                let mut amount = zero();
                if valid {
                    amount = self.ledger.value_at(field, actor);
                    waiting = self.ledger.value_at(waiting_field, actor);
                }
                self.mark_transit(ring_mask, field.cell(actor), amount, members);
                self.mark_transit(ring_mask, waiting_field.cell(actor), waiting, members);
                total.add(amount);
                total.add(waiting);
            }
        }
        total.check(held, control);
    }

    fn mark_transit(
        &self,
        ring_mask: &mut [u32],
        cell: u32,
        amount: Ticks,
        members: &Members,
    ) {
        let block = cell * comptime!(TICK_WORDS as u32)
            / bad_econ_compute::gpu::snapshot::SNAPSHOT_BLOCK_WORDS as u32;
        match comptime!(self.tracking) {
            RingTracking::ObservedPlane | RingTracking::ObservedOccupiedPlane => {
                let present = plane_any(!equal(amount, zero()));
                if present && members.unit.is_multiple_of(32) {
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
            if comptime!(config.payroll == PayrollTax::Withheld) {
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
                        .value_at(LedgerField::indexed_good(self.ledger.config, GoodAccount::Transit, good), actor),
                );
            }
            transit.check(self.ledger.value(Field::Transit, actor), control);
            if comptime!(self.seeding.seeds(self.tracking, tables.ring_occupancy)) {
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
                comptime!(config.household_members == HouseholdMembers::Multiple),
                self.ledger.number(Field::LivingMembers, actor),
                1,
            );
            wealth.bin = observation::wealth_bin(&self.ledger, actor, living);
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
