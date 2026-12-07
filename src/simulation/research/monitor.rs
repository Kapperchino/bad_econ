use super::{
    access::{ResearchView, ResearchViewExpand},
    kernels::{AttemptOutcome, STRIKE_SCORE_SPAN, StrikeParticipation},
    layout::*,
    nonlinear::PROBABILITY_SCALE,
};
use crate::{
    domain::{Good, research::RESEARCH_SCALE},
    simulation::storage::{
        codes::{code_word, good_word_at},
        layout::TICK_WORDS,
        words::*,
    },
};
use cubecl::prelude::*;

#[cube]
impl ResearchView {
    pub fn summarize(&mut self, id: usize) {
        let metrics = comptime!(SummaryLayout::WORDS / TICK_WORDS);
        let shards = self.shards as usize;
        let shard = id / metrics;
        let metric = id % metrics;
        if shard < shards {
            let mut total = zero();
            let labs = self.parameters.shard(ResearchTable::Lab, shards, shard);
            if metric < SummaryLayout::CONSUMED / TICK_WORDS + Good::COUNT {
                for index in labs.start()..labs.end() {
                    let lab = self.parameters.row(ResearchTable::Lab, index);
                    total = plus(total, self.state.lab_consumed(&lab.saved, metric))
                        .record(&mut self.control);
                }
            }
            let projects = self.parameters.shard(ResearchTable::Project, shards, shard);
            for index in projects.start()..projects.end() {
                let project = self.parameters.row(ResearchTable::Project, index);
                if metric == SummaryLayout::ATTEMPTS / TICK_WORDS {
                    total = plus(
                        total,
                        self.state.amount(&project.saved, ProjectState::ATTEMPTS),
                    )
                    .record(&mut self.control);
                }
                if metric == SummaryLayout::DISCOVERIES / TICK_WORDS {
                    total = plus(
                        total,
                        self.state.amount(&project.saved, ProjectState::DISCOVERIES),
                    )
                    .record(&mut self.control);
                }
            }
            let machines = self.parameters.shard(ResearchTable::Machine, shards, shard);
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
                    .record(&mut self.control);
                }
                if metric == SummaryLayout::REMAINING_SERVICE / TICK_WORDS {
                    total = plus(
                        total,
                        self.state.amount(&machine.saved, MachineState::REMAINING),
                    )
                    .record(&mut self.control);
                }
            }
            let stocks = self.parameters.shard(ResearchTable::Stock, shards, shard);
            if metric == SummaryLayout::NATURAL_STOCK / TICK_WORDS {
                for index in stocks.start()..stocks.end() {
                    let stock = self.parameters.row(ResearchTable::Stock, index);
                    total = plus(
                        total,
                        ticks(self.state.number(&stock.saved, StockState::STOCK), 0),
                    )
                    .record(&mut self.control);
                }
            }
            let strikes = self.parameters.shard(ResearchTable::Strike, shards, shard);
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
                    .record(&mut self.control);
                }
            }
            self.output
                .set_amount(id as u32 * comptime!(TICK_WORDS as u32), total);
        }
    }

    pub fn audit(&mut self, id: usize) {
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
                self.record_mismatch();
            }
        }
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
                self.record_mismatch();
            }
        }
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
                self.record_mismatch();
            }
        }
        if self.parameters.contains(ResearchTable::Stock, id) {
            let stock = self.parameters.row(ResearchTable::Stock, id);
            if self.state.number(&stock.saved, StockState::STOCK)
                > self
                    .records
                    .number(&stock.definition, StockLayout::CAPACITY)
            {
                self.record_mismatch();
            }
        }
        if self.parameters.contains(ResearchTable::Strike, id) {
            let saved = self.parameters.row(ResearchTable::Strike, id).saved;
            if self.state.number(&saved, StrikeState::SCORE) > STRIKE_SCORE_SPAN
                || self.state.number(&saved, StrikeState::PROBABILITY) > PROBABILITY_SCALE
                || self.state.number(&saved, StrikeState::PARTICIPATION)
                    > code_word::<StrikeParticipation>(StrikeParticipation::Striking)
            {
                self.record_mismatch();
            }
        }
    }
}
