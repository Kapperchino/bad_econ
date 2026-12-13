use super::{
    access::{ResearchParameters, ResearchStore, ResearchWords, record_mismatch},
    kernels::{AttemptOutcome, STRIKE_SCORE_SPAN, StrikeParticipation, SummaryInput},
    layout::*,
    nonlinear::PROBABILITY_SCALE,
};
pub use bad_econ_compute::storage::{
    codes::{code_word, good_word_at},
    layout::TICK_WORDS,
    tiles::Words,
    words::*,
};
use bad_econ_domain::{Good, research::RESEARCH_SCALE};
use cubecl::prelude::*;

#[derive(CubeType)]
pub(super) struct Tally {
    state: ResearchWords,
    parameters: ResearchParameters,
    records: ResearchWords,
    output: Words,
    shards: u32,
}

#[cube]
impl Tally {
    pub fn new(input: &SummaryInput) -> Tally {
        Tally {
            state: input.store.state.clone(),
            parameters: input.store.parameters.clone(),
            records: input.store.records.clone(),
            output: input.output.clone(),
            shards: input.shards,
        }
    }

    pub fn summarize(&mut self, id: usize, control: &mut [u32]) {
        let metrics = comptime!(SummaryLayout::WORDS / TICK_WORDS);
        let shards = self.shards as usize;
        let shard = id / metrics;
        let metric = id % metrics;
        if shard < shards {
            let mut total = zero();
            total = self.lab_totals(total, shard, metric, control);
            total = self.project_totals(total, shard, metric, control);
            total = self.machine_totals(total, shard, metric, control);
            total = self.stock_totals(total, shard, metric, control);
            total = self.strike_totals(total, shard, metric, control);
            self.output
                .set_amount(id as u32 * comptime!(TICK_WORDS as u32), total);
        }
    }

    fn lab_totals(&self, start: Ticks, shard: usize, metric: usize, control: &mut [u32]) -> Ticks {
        let mut total = start;
        let labs = self
            .parameters
            .shard(ResearchTable::Lab, self.shards as usize, shard);
        if metric < SummaryLayout::CONSUMED / TICK_WORDS + Good::COUNT {
            for index in labs.start()..labs.end() {
                let lab = self.parameters.row(ResearchTable::Lab, index);
                total = plus(total, self.state.lab_consumed(&lab.saved, metric)).record(control);
            }
        }
        total
    }

    fn project_totals(
        &self,
        start: Ticks,
        shard: usize,
        metric: usize,
        control: &mut [u32],
    ) -> Ticks {
        let mut total = start;
        let projects = self
            .parameters
            .shard(ResearchTable::Project, self.shards as usize, shard);
        for index in projects.start()..projects.end() {
            let project = self.parameters.row(ResearchTable::Project, index);
            if metric == SummaryLayout::ATTEMPTS / TICK_WORDS {
                total = plus(
                    total,
                    self.state.amount(&project.saved, ProjectState::ATTEMPTS),
                )
                .record(control);
            }
            if metric == SummaryLayout::DISCOVERIES / TICK_WORDS {
                total = plus(
                    total,
                    self.state.amount(&project.saved, ProjectState::DISCOVERIES),
                )
                .record(control);
            }
        }
        total
    }

    fn machine_totals(
        &self,
        start: Ticks,
        shard: usize,
        metric: usize,
        control: &mut [u32],
    ) -> Ticks {
        let mut total = start;
        let machines = self
            .parameters
            .shard(ResearchTable::Machine, self.shards as usize, shard);
        for index in machines.start()..machines.end() {
            let machine = self.parameters.row(ResearchTable::Machine, index);
            if metric < SummaryLayout::CONSUMED / TICK_WORDS + Good::COUNT
                && self
                    .records
                    .number(&machine.definition, MachineLayout::MAINTENANCE_GOOD)
                    == good_word_at(metric)
            {
                total = plus(
                    total,
                    self.state.amount(&machine.saved, MachineState::CONSUMED),
                )
                .record(control);
            }
            if metric == SummaryLayout::REMAINING_SERVICE / TICK_WORDS {
                total = plus(
                    total,
                    self.state.amount(&machine.saved, MachineState::REMAINING),
                )
                .record(control);
            }
        }
        total
    }

    fn stock_totals(
        &self,
        start: Ticks,
        shard: usize,
        metric: usize,
        control: &mut [u32],
    ) -> Ticks {
        let mut total = start;
        let stocks = self
            .parameters
            .shard(ResearchTable::Stock, self.shards as usize, shard);
        if metric == SummaryLayout::NATURAL_STOCK / TICK_WORDS {
            for index in stocks.start()..stocks.end() {
                let stock = self.parameters.row(ResearchTable::Stock, index);
                total = plus(
                    total,
                    ticks(self.state.number(&stock.saved, StockState::STOCK), 0),
                )
                .record(control);
            }
        }
        total
    }

    fn strike_totals(
        &self,
        start: Ticks,
        shard: usize,
        metric: usize,
        control: &mut [u32],
    ) -> Ticks {
        let mut total = start;
        let strikes = self
            .parameters
            .shard(ResearchTable::Strike, self.shards as usize, shard);
        if metric == SummaryLayout::STRIKING / TICK_WORDS {
            for index in strikes.start()..strikes.end() {
                let strike = self.parameters.row(ResearchTable::Strike, index);
                total = plus(
                    total,
                    ticks(
                        self.state.number(&strike.saved, StrikeState::PARTICIPATION),
                        0,
                    ),
                )
                .record(control);
            }
        }
        total
    }
}

#[derive(CubeType)]
pub(super) struct Auditor {
    state: ResearchWords,
    parameters: ResearchParameters,
    records: ResearchWords,
}

#[cube]
impl Auditor {
    pub fn new(store: &ResearchStore) -> Auditor {
        Auditor {
            state: store.state.clone(),
            parameters: store.parameters.clone(),
            records: store.records.clone(),
        }
    }

    pub fn audit(&self, id: usize, control: &mut [u32]) {
        self.audit_lab(id, control);
        self.audit_project(id, control);
        self.audit_machine(id, control);
        self.audit_stock(id, control);
        self.audit_strike(id, control);
    }

    fn audit_lab(&self, id: usize, control: &mut [u32]) {
        if self.parameters.contains(ResearchTable::Lab, id) {
            let lab = self.parameters.row(ResearchTable::Lab, id);
            let discovered = self.state.number(&lab.saved, LabState::DISCOVERED);
            let mastered = self.state.number(&lab.saved, LabState::MASTERED);
            let permitted = self.state.number(&lab.saved, LabState::PERMITTED);
            let adopted = self.state.number(&lab.saved, LabState::ADOPTED);
            if mastered & !discovered != 0
                || adopted & !(mastered & permitted) != 0
                || permitted != self.records.number(&lab.definition, LabLayout::PERMITTED)
                || self.records.number(&lab.definition, LabLayout::DISCOVERED) & !discovered != 0
                || self.records.number(&lab.definition, LabLayout::MASTERED) & !mastered != 0
                || self.records.number(&lab.definition, LabLayout::ADOPTED) & !adopted != 0
            {
                record_mismatch(control);
            }
        }
    }

    fn audit_project(&self, id: usize, control: &mut [u32]) {
        if self.parameters.contains(ResearchTable::Project, id) {
            let saved = self.parameters.row(ResearchTable::Project, id).saved;
            if self.state.number(&saved, ProjectState::EXPOSURE) > RESEARCH_SCALE
                || self.state.number(&saved, ProjectState::OUTCOME)
                    > code_word::<AttemptOutcome>(AttemptOutcome::Discovered)
                || self.state.number(&saved, ProjectState::PROBABILITY) > PROBABILITY_SCALE
                || lt(
                    self.state.amount(&saved, ProjectState::ATTEMPTS),
                    self.state.amount(&saved, ProjectState::DISCOVERIES),
                )
            {
                record_mismatch(control);
            }
        }
    }

    fn audit_machine(&self, id: usize, control: &mut [u32]) {
        if self.parameters.contains(ResearchTable::Machine, id) {
            let machine = self.parameters.row(ResearchTable::Machine, id);
            let initial = self
                .records
                .amount(&machine.definition, MachineLayout::INITIAL_SERVICE);
            if self.state.number(&machine.saved, MachineState::CONDITION) > RESEARCH_SCALE
                || self
                    .state
                    .number(&machine.saved, MachineState::MAINTENANCE_RESTORATION)
                    != 0
                || lt(
                    initial,
                    self.state.amount(&machine.saved, MachineState::REMAINING),
                )
            {
                record_mismatch(control);
            }
        }
    }

    fn audit_stock(&self, id: usize, control: &mut [u32]) {
        if self.parameters.contains(ResearchTable::Stock, id) {
            let stock = self.parameters.row(ResearchTable::Stock, id);
            if self.state.number(&stock.saved, StockState::STOCK)
                > self
                    .records
                    .number(&stock.definition, StockLayout::CAPACITY)
            {
                record_mismatch(control);
            }
        }
    }

    fn audit_strike(&self, id: usize, control: &mut [u32]) {
        if self.parameters.contains(ResearchTable::Strike, id) {
            let saved = self.parameters.row(ResearchTable::Strike, id).saved;
            if self.state.number(&saved, StrikeState::SCORE) > STRIKE_SCORE_SPAN
                || self.state.number(&saved, StrikeState::PROBABILITY) > PROBABILITY_SCALE
                || self.state.number(&saved, StrikeState::PARTICIPATION)
                    > code_word::<StrikeParticipation>(StrikeParticipation::Striking)
            {
                record_mismatch(control);
            }
        }
    }
}
