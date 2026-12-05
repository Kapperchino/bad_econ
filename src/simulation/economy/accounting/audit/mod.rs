use crate::simulation::capabilities::PlaneProfile;
use crate::simulation::economy::*;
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
        audit: crate::simulation::RegistryAudit,
        records: &[crate::simulation::registry::records::PendingRecord],
        settlement: Option<&crate::simulation::registry::settlement::SettlementBatch>,
    ) -> Self {
        match (
            audit,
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
            #[cfg(test)]
            (crate::simulation::RegistryAudit::Full, _, _) => Self::Updated,
            (_, None, true) => Self::Existing,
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
            crate::simulation::gpu::tensor::reset_ring_mask(
                device,
                mask,
                crate::simulation::gpu::tensor::RingMaskState::Empty,
            );
        }
        let ring_mask = self.ring_mask.unwrap_or(self.control);
        let validation_workgroup = 128;
        ActorValidation::launch_tiled(
            device,
            dispatch(
                validation_workgroup,
                count.div_ceil(validation_workgroup as usize),
                match self.rings {
                    RingValidation::All | RingValidation::Occupied => Good::COUNT + 1,
                    RingValidation::Unchanged
                    | RingValidation::Selected(_)
                    | RingValidation::Changed { .. } => 1,
                },
            ),
            |_| ValidationInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                config: config.launch(),
                control: self.control.buffer_arg(),
                ring_mask: ring_mask.buffer_arg(),
                ring_tracking: actor_ring_tracking,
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
                    control: self.control.buffer_arg(),
                    ring_mask: ring_mask.buffer_arg(),
                    ring_tracking,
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
    control: Box<[Atomic<u32>]>,
    ring_mask: Box<[Atomic<u32>]>,
    #[cube(comptime)]
    ring_tracking: RingTracking,
}

#[derive(CubeType)]
struct ValidationTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    control: Box<[Atomic<u32>]>,
    ring_mask: Box<[Atomic<u32>]>,
    #[cube(comptime)]
    ring_tracking: RingTracking,
}

#[cube]
impl ValidationTiles {
    fn of(input: ValidationInput) -> ValidationTiles {
        ValidationTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            control: input.control,
            ring_mask: input.ring_mask,
            ring_tracking: comptime!(input.ring_tracking),
        }
    }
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
    control: Box<[Atomic<u32>]>,
    ring_mask: Box<[Atomic<u32>]>,
    #[cube(comptime)]
    ring_tracking: RingTracking,
}

#[derive(CubeType)]
struct SelectedValidationTiles {
    state: Words,
    indices: Words,
    config: EconomyConfig,
    control: Box<[Atomic<u32>]>,
    ring_mask: Box<[Atomic<u32>]>,
    #[cube(comptime)]
    ring_tracking: RingTracking,
}

#[cube]
impl SelectedValidationTiles {
    fn of(input: SelectedValidationInput) -> SelectedValidationTiles {
        SelectedValidationTiles {
            state: Words::buffer(&input.state),
            indices: Words::buffer(&input.indices),
            config: EconomyConfig::of(input.config),
            control: input.control,
            ring_mask: input.ring_mask,
            ring_tracking: comptime!(input.ring_tracking),
        }
    }
}

struct SelectedValidation;

#[cube]
impl Kernel for SelectedValidation {
    type Input = SelectedValidationInput;

    fn execute(input: SelectedValidationInput, space: &Partitioning) {
        let input = SelectedValidationTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let index = members.item;
                if index < input.indices.len() as u32 {
                    let audit = LedgerAudit::new(
                        &input.state,
                        &input.config,
                        &input.control,
                        &input.ring_mask,
                        comptime!(input.ring_tracking),
                    );
                    audit.validate_ring(
                        input.indices.get(index),
                        group.coord(LANES) as u32,
                        &members,
                    );
                }
            }
        }
    }
}

#[cube]
impl Kernel for ActorValidation {
    type Input = ValidationInput;

    fn execute(input: ValidationInput, space: &Partitioning) {
        let input = ValidationTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let actors = input.actors.clone();
                let audit = LedgerAudit::new(
                    &input.state,
                    &input.config,
                    &input.control,
                    &input.ring_mask,
                    comptime!(input.ring_tracking),
                );
                audit.validate_actors(&actors, group.coord(LANES) as u32, &members);
            }
        }
    }
}

#[derive(CubeType)]
struct LedgerAudit<'a> {
    ledger: TickLedger<'a>,
    control: &'a [Atomic<u32>],
    ring_mask: &'a [Atomic<u32>],
    #[cube(comptime)]
    tracking: RingTracking,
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

    fn check(&self, held: Ticks, control: &[Atomic<u32>]) {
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
        control: &'a [Atomic<u32>],
        ring_mask: &'a [Atomic<u32>],
        #[comptime] tracking: RingTracking,
    ) -> Self {
        LedgerAudit::<'a> {
            ledger: TickLedger::new(state, config),
            control,
            ring_mask,
            tracking,
        }
    }

    fn validate_actors(&self, actors: &ActorTable, task: u32, members: &Members) {
        let config = self.ledger.config;
        let actor = members.item;
        match task {
            0 => {
                self.validate_actor(actors, actor);
                self.household_histograms(actors, actor, members);
            }
            _ => match comptime!(self.tracking) {
                RingTracking::ObservedPlane | RingTracking::ObservedOccupiedPlane => {
                    self.validate_ring(actor, task - 1, members);
                }
                _ => {
                    if actor < config.actors {
                        self.validate_ring(actor, task - 1, members);
                    }
                }
            },
        }
    }

    fn validate_ring(&self, actor: u32, good: u32, members: &Members) {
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
                    present = config.ring_occupied(actor, good);
                }
                plane_any(present)
            }
            _ => true,
        };
        let mut total = TransitTotal::new();
        if scan {
            let seed = comptime!(
                self.tracking != RingTracking::ObservedOccupiedPlane
                    && config.ring_occupancy_mode == Feature::Enabled
            );
            let mut populated = false;
            for slot in 0u32..config.ring {
                let field = config.delivery_column(good, slot);
                let mut waiting = zero();
                let mut amount = zero();
                if valid {
                    amount = self.ledger.value_at(field, actor);
                    waiting = self.ledger.value_at(config.waiting_column(field), actor);
                }
                if seed {
                    populated |= !equal(amount, zero()) || !equal(waiting, zero());
                }
                self.mark_transit(actor, field, amount, members);
                self.mark_transit(actor, config.waiting_column(field), waiting, members);
                total.add(amount);
                total.add(waiting);
            }
            if seed && populated {
                config.mark_ring_occupancy(actor, good);
            }
        }
        total.check(held, self.control);
    }

    fn mark_transit(&self, actor: u32, field: u32, amount: Ticks, members: &Members) {
        let config = self.ledger.config;
        let block = (field * config.state_stride + actor) * 2
            / crate::simulation::gpu::tensor::SNAPSHOT_BLOCK_WORDS as u32;
        match comptime!(self.tracking) {
            RingTracking::ObservedPlane | RingTracking::ObservedOccupiedPlane => {
                let present = plane_any(!equal(amount, zero()));
                if present && members.unit % 32 == 0 {
                    self.ring_mask[block as usize].store(1);
                }
            }
            RingTracking::Observed => {
                if !equal(amount, zero()) {
                    self.ring_mask[block as usize].store(1);
                }
            }
            RingTracking::Untracked => (),
        }
    }

    fn validate_actor(&self, actors: &ActorTable, actor: u32) {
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
                    self.control,
                );
                if !equal(payroll_reserve, accrued.reserve)
                    || !equal(tax, accrued.tax)
                    || !equal(charge, accrued.charge)
                {
                    KernelFaults::new(comptime!(FaultFlags::PAYROLL_MISMATCH)).record(self.control);
                }
            }
            if !equal(self.ledger.value(Field::Escrow, actor), zero())
                || !equal(self.ledger.value(Field::Pipeline, actor), zero())
                || !equal(self.ledger.value(Field::Due, actor), zero())
            {
                KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS))
                    .record(self.control);
            }
            let mut transit = TransitTotal::new();
            for good in 0u32..Good::COUNT as u32 {
                transit.add(
                    self.ledger
                        .value_at(indexed_good_column(GoodAccount::Transit, good), actor),
                );
            }
            transit.check(self.ledger.value(Field::Transit, actor), self.control);
        }
    }

    fn household_histograms(&self, actors: &ActorTable, actor: u32, members: &Members) {
        let config = self.ledger.config;
        let histograms = Shared::<[Atomic<u32>]>::new_slice(comptime!(
            SummaryLayout::WEALTH_BINS + SummaryLayout::REGIONS
        ));
        let mut index = members.unit;
        while index < SummaryLayout::WEALTH_BINS as u32 + SummaryLayout::REGIONS as u32 {
            histograms[index as usize].store(0);
            index += members.width;
        }
        sync_cube();
        if actor < config.actors && actors.kind(actor).is_household() {
            let members = select(
                comptime!(config.cohorts == Feature::Enabled),
                self.ledger.number(Field::LivingMembers, actor),
                1,
            );
            let bin = observation::wealth_bin::<TickLedger>(&self.ledger, actor, members);
            histograms[bin as usize].fetch_add(members);
            let shortage = self.ledger.number(Field::Shortage, actor);
            if shortage > 0 {
                let region = observation::histogram_region(actors, config, actor);
                histograms[(SummaryLayout::WEALTH_BINS as u32 + region) as usize]
                    .fetch_add(shortage);
            }
        }
        sync_cube();
        index = members.unit;
        while index < SummaryLayout::WEALTH_BINS as u32 + SummaryLayout::REGIONS as u32 {
            let count = histograms[index as usize].load();
            let target = select(
                index < SummaryLayout::WEALTH_BINS as u32,
                SummaryLayout::WEALTH_START as u32 + index,
                SummaryLayout::REGIONS_START as u32 + index - SummaryLayout::WEALTH_BINS as u32,
            );
            if count > 0 {
                self.control[target as usize].fetch_add(count);
            }
            index += members.width;
        }
    }
}

#[cfg(test)]
mod tests;
