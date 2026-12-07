use super::InputGoods;
use crate::simulation::economy::*;

pub(in crate::simulation) mod labor;
pub(in crate::simulation) mod payroll;
pub(in crate::simulation) mod quantity;

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation::economy) struct JobRange {
    pub start: u32,
    pub length: u32,
    pub peer: u32,
}

#[cube]
impl JobRange {
    pub(in crate::simulation::economy) fn load(
        scratch: &Words,
        count: u32,
        source: u32,
        job: u32,
    ) -> JobRange {
        let start = scratch.get(scratch_slot(ScratchRegion::RangeStarts, count, job));
        let length = scratch.get(scratch_slot(ScratchRegion::RangeLengths, count, job));
        JobRange {
            start,
            length,
            peer: scratch.get(SortedOrders::new(source, count).peer(start) as u32),
        }
    }

    pub(in crate::simulation::economy) fn end(&self) -> u32 {
        self.start + self.length
    }

    pub(in crate::simulation::economy) fn complete(
        &self,
        scratch: &mut Words,
        count: u32,
        job: u32,
    ) {
        record_evidence(scratch, count, job, self.length);
    }
}

#[cube]
pub(in crate::simulation::economy) fn record_evidence(
    scratch: &mut Words,
    count: u32,
    job: u32,
    completed: u32,
) {
    scratch.set(scratch_slot(ScratchRegion::Evidence, count, job), completed);
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation::economy) struct Evidence {
    pub completed: u32,
    pub progress: u32,
}

#[cube]
impl Evidence {
    pub(in crate::simulation::economy) fn empty() -> Evidence {
        Evidence {
            completed: 0u32,
            progress: 0u32,
        }
    }

    pub(in crate::simulation::economy) fn add(&mut self, completed: u32) {
        self.completed += completed;
        self.progress = max(self.progress, completed);
    }

    pub(in crate::simulation::economy) fn commit(
        &self,
        control: &mut [u32],
        members: &crate::simulation::system::Members,
    ) {
        let completed = parallel::reduce::<u32>(self.completed, comptime!(Reduction::Sum), members);
        let progress =
            parallel::reduce::<u32>(self.progress, comptime!(Reduction::Maximum), members);
        if members.unit == 0 {
            control[COMPLETED_WORD] = control[COMPLETED_WORD] + completed;
            control[PROGRESS_WORD] = max(control[PROGRESS_WORD], progress);
        }
    }
}

#[cube]
pub(in crate::simulation::economy) fn fold_evidence(
    scratch: &mut Words,
    control: &mut [u32],
    count: u32,
    jobs: u32,
    members: &crate::simulation::system::Members,
) {
    let mut evidence = Evidence::empty();
    let mut job = members.unit;
    while job < jobs {
        let cell = scratch_slot(ScratchRegion::Evidence, count, job);
        evidence.add(scratch.get(cell));
        scratch.set(cell, 0u32);
        job += members.width;
    }
    evidence.commit(control, members);
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct SettlementInput {
    pub state: Box<[u32]>,
    pub actors: Box<[u32]>,
    pub config: EconomySettings,
    pub tables: MarketTables,
    pub proposals: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub control: Box<[u32]>,
    pub parameters: EconomyParameters,
}

#[derive(CubeType)]
pub(in crate::simulation) struct SettlementTiles {
    pub state: Words,
    pub actors: ActorTable,
    pub config: EconomyConfig,
    pub tables: MarketTables,
    pub proposals: Words,
    pub scratch: Words,
    pub control: Box<[u32]>,
    pub parameters: EconomyParameters,
}

#[cube]
impl SettlementTiles {
    pub(in crate::simulation) fn of(input: SettlementInput) -> SettlementTiles {
        SettlementTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            proposals: Words::buffer(&input.proposals),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            parameters: input.parameters,
        }
    }
}

impl SettlementInputLaunch {
    pub(in crate::simulation) fn for_market(
        simulation: &crate::simulation::Simulation,
        parameters: &EconomyParameters,
    ) -> Self {
        Self {
            state: simulation.economy.state.buffer_arg(),
            actors: simulation.economy.actors.buffer_arg(),
            config: simulation.economy.config.launch(),
            tables: simulation.economy.config.tables(),
            proposals: simulation.market.work.proposals.buffer_arg(),
            scratch: simulation.market.work.scratch.buffer_arg(),
            control: simulation.economy.control.buffer_arg(),
            parameters: parameters.launch(),
        }
    }
}

#[derive(CubeType)]
struct UniformCapacity {
    available: u32,
    overflow: u32,
}

#[cube]
pub(in crate::simulation::economy) fn bounded_capacity(
    balance: Ticks,
    amount: Ticks,
    limit: u32,
) -> u32 {
    let product = times(amount, limit);
    if !product.faults.is_empty() || lt(balance, product.value) {
        let mut low = 0;
        let mut high = limit;
        while low < high {
            let middle = low + ceildiv(high - low, 2);
            let product = times(amount, middle);
            let fits = product.faults.is_empty() && !lt(balance, product.value);
            low = select(fits, middle, low);
            high = select(fits, high, middle - 1);
        }
        low
    } else {
        limit
    }
}

#[cube]
impl UniformCapacity {
    fn limit(&self) -> u32 {
        min(self.available, self.overflow)
    }

    fn decision(&self, prior: KernelEventStatus, preceding: u32) -> UnitDecision {
        let before = min(preceding, self.limit());
        let overflow = before >= self.overflow;
        let mut status = KernelEventStatus::new(comptime!(EventStatus::Rejected));
        if prior.contains(comptime!(EventStatus::Accepted)) && preceding < self.limit() {
            status.set(comptime!(EventStatus::Accepted));
        }
        if overflow || prior.contains(comptime!(EventStatus::Faulted)) {
            status.set(comptime!(EventStatus::Faulted));
        }
        UnitDecision { status, overflow }
    }
}

#[derive(CubeType)]
struct UnitDecision {
    status: KernelEventStatus,
    overflow: bool,
}
