use super::{
    access::{ResearchRow, ResearchView, ResearchViewExpand},
    kernels::{AdoptionCode, AttemptOutcome, StrikeParticipation, StrikeScore},
    layout::*,
    nonlinear::{PROBABILITY_SCALE, hazard, sigmoid},
};
use crate::{
    domain::{Field, Good, GoodAccount, ProductionMethod, research::RESEARCH_SCALE},
    simulation::storage::{
        codes::{Code, ConsentCode, code_word},
        rows::RowIndex,
        state::{ReadLedger, ReadLedgerExpand},
        words::*,
    },
};
use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
struct LabParticipants {
    owner: u32,
    researcher: u32,
}

#[cube]
impl<'a> ResearchView<'a> {
    pub fn select_method(&mut self, id: usize) {
        if self.parameters.contains(ResearchTable::Lab, id) {
            let lab = self.parameters.row(ResearchTable::Lab, id);
            let owner = self.records.number(&lab.definition, LabLayout::OWNER);
            let first = self
                .records
                .number(&lab.definition, LabLayout::FIRST_METHOD);
            let end = first
                + self
                    .records
                    .number(&lab.definition, LabLayout::METHOD_COUNT);
            for index in first..end {
                let method = self.parameters.method(index);
                let required = self.records.number(&method, MethodLayout::REQUIREMENTS);
                if self.state.lab_access(&lab.saved) & required == required {
                    let identity = self.records.number(&method, MethodLayout::IDENTITY);
                    let mill = identity
                        == code_word::<ProductionMethod>(ProductionMethod::SteamMilling)
                        && self.parameters.historical_mills > 0;
                    if mill {
                        self.main.set_number(Field::MillSteamAccess, owner, 1);
                    } else {
                        self.main.set_number(Field::ActiveMethod, owner, identity);
                        self.main.set_number(
                            Field::LaborMinutes,
                            owner,
                            self.records.number(&method, MethodLayout::LABOR_MINUTES),
                        );
                        self.main.set_number(
                            Field::InputTicks,
                            owner,
                            self.records.number(&method, MethodLayout::INPUT_TICKS),
                        );
                        self.main.set_number(
                            Field::OutputTicks,
                            owner,
                            self.records.number(&method, MethodLayout::OUTPUT_TICKS),
                        );
                        self.main.set_number(
                            Field::FirstInput,
                            owner,
                            self.records.number(&method, MethodLayout::FIRST_INPUT),
                        );
                        self.main.set_number(
                            Field::SecondInput,
                            owner,
                            self.records.number(&method, MethodLayout::SECOND_INPUT),
                        );
                    }
                }
            }
        }
    }

    pub fn open_project(&mut self, id: usize) {
        if self.parameters.contains(ResearchTable::Project, id) {
            let saved = self.parameters.row(ResearchTable::Project, id).saved;
            self.state.set_number(
                &saved,
                ProjectState::OUTCOME,
                code_word::<AttemptOutcome>(AttemptOutcome::Idle),
            );
        }
    }

    pub fn production_readiness(&mut self, id: usize) {
        if self.parameters.contains(ResearchTable::Lab, id) {
            let lab = self.parameters.row(ResearchTable::Lab, id);
            let required = self
                .records
                .number(&lab.definition, LabLayout::PRODUCTION_REQUIREMENTS);
            if (self.state.lab_access(&lab.saved) & required) != required {
                self.cap_plan(
                    self.records.number(&lab.definition, LabLayout::OWNER),
                    zero(),
                );
            }
        }
    }

    pub fn strike(&mut self, id: usize) {
        if self.parameters.contains(ResearchTable::Strike, id) {
            let strike = self.parameters.row(ResearchTable::Strike, id);
            let positive = 2 * self
                .records
                .number(&strike.definition, StrikeLayout::GRIEVANCE)
                + self
                    .records
                    .number(&strike.definition, StrikeLayout::SOLIDARITY)
                + self.records.number(&strike.definition, StrikeLayout::TRUST)
                + self
                    .records
                    .number(&strike.definition, StrikeLayout::EFFICACY)
                + self.records.number(&strike.definition, StrikeLayout::PEERS);
            let negative = 2 * self.records.number(&strike.definition, StrikeLayout::COST)
                + self.records.number(&strike.definition, StrikeLayout::RISK)
                + 1500;
            let score = i32::cast_from(positive) - i32::cast_from(negative);
            let probability = sigmoid(score, self.table);
            let random = self.samples[id];
            let participation = Code::<StrikeParticipation>::select(
                random < probability as f32 / PROBABILITY_SCALE as f32,
                Code::<StrikeParticipation>::of(StrikeParticipation::Striking),
                Code::<StrikeParticipation>::of(StrikeParticipation::Working),
            );
            self.state.set_number(
                &strike.saved,
                StrikeState::SCORE,
                StrikeScore::encode(score).word(),
            );
            self.state
                .set_number(&strike.saved, StrikeState::PROBABILITY, probability);
            self.state.set_number(
                &strike.saved,
                StrikeState::PARTICIPATION,
                participation.bits(),
            );
            if participation.is(StrikeParticipation::Striking) {
                self.main.set(
                    Field::Time,
                    self.records
                        .number(&strike.definition, StrikeLayout::HOUSEHOLD),
                    zero(),
                );
            }
        }
    }

    pub fn research(&mut self, id: usize) {
        if self.parameters.contains(ResearchTable::Lab, id) {
            let lab = self.parameters.row(ResearchTable::Lab, id);
            let participants = LabParticipants {
                owner: self.records.number(&lab.definition, LabLayout::OWNER),
                researcher: self.records.number(&lab.definition, LabLayout::RESEARCHER),
            };
            let first = self
                .records
                .number(&lab.definition, LabLayout::FIRST_PROJECT);
            let end = first
                + self
                    .records
                    .number(&lab.definition, LabLayout::PROJECT_COUNT);
            let adoption = Code::<AdoptionCode>::load(
                self.records.number(&lab.definition, LabLayout::ADOPTION),
            );
            for project in first..end {
                self.attempt(&lab, &participants, project as usize);
                if adoption.is_not(AdoptionCode::Manual) {
                    self.state.adopt(&lab.saved);
                }
            }
            if adoption.is_not(AdoptionCode::Manual) {
                self.state.adopt(&lab.saved);
            }
        }
    }

    fn attempt(&mut self, lab: &ResearchRow, participants: &LabParticipants, id: usize) {
        let project = self.parameters.row(ResearchTable::Project, id);
        let exposure = self.state.number(&project.saved, ProjectState::EXPOSURE);
        let effort = self
            .records
            .number(&project.definition, ProjectLayout::LABOR_MINUTES);
        let probability = self.discovery_probability(&project.definition, exposure, effort);
        self.state
            .set_number(&project.saved, ProjectState::PROBABILITY, probability);

        let mut outcome = self.check_resources(lab, &project.definition, participants, effort);
        if outcome == code_word::<AttemptOutcome>(AttemptOutcome::Failed) {
            for good in 0..Good::COUNT {
                let word = good as u32 + 1;
                let used = ticks(self.records.project_input(&project.definition, good), 0);
                let remaining = minus(
                    self.main
                        .good_value(GoodAccount::Inventory, word, participants.owner),
                    used,
                );
                self.main
                    .set_good(GoodAccount::Inventory, word, participants.owner, remaining);
                self.state.consume(&lab.saved, good, used, self.control);
            }
            let time = self.main.value(Field::Time, participants.researcher);
            self.main.set(
                Field::Time,
                participants.researcher,
                minus(time, ticks(effort, 0)),
            );
            self.main.increase(
                self.control,
                Field::ResearchMinutes,
                participants.researcher,
                ticks(effort, 0),
            );
            self.state.increase(
                &project.saved,
                ProjectState::ATTEMPTS,
                ticks(1, 0),
                self.control,
            );
            if self.samples[id] < probability as f32 / PROBABILITY_SCALE as f32 {
                outcome = code_word::<AttemptOutcome>(AttemptOutcome::Discovered);
                self.state.increase(
                    &project.saved,
                    ProjectState::DISCOVERIES,
                    ticks(1, 0),
                    self.control,
                );
                let discovered = self.state.number(&lab.saved, LabState::DISCOVERED)
                    | self
                        .records
                        .number(&project.definition, ProjectLayout::OUTCOMES);
                self.state
                    .set_number(&lab.saved, LabState::DISCOVERED, discovered);
            }
        }
        self.state
            .set_number(&project.saved, ProjectState::OUTCOME, outcome);
        let signal = hazard(
            self.records
                .number(&project.definition, ProjectLayout::SIGNAL),
            self.table,
        );
        self.state.set_number(
            &project.saved,
            ProjectState::EXPOSURE,
            exposure + (RESEARCH_SCALE - exposure) * signal / PROBABILITY_SCALE,
        );
    }

    fn discovery_probability(&self, project: &RowIndex, exposure: u32, effort: u32) -> u32 {
        let correlated = exposure
            * self.records.number(project, ProjectLayout::CAPACITY)
            * self.records.number(project, ProjectLayout::RELATEDNESS)
            / (RESEARCH_SCALE * RESEARCH_SCALE);
        let mut power = u32::new(comptime!(RESEARCH_SCALE as i64));
        for _step in 0..self.records.number(project, ProjectLayout::SHAPE) {
            power = power * (RESEARCH_SCALE - correlated) / RESEARCH_SCALE;
        }
        let minimum = self.records.number(project, ProjectLayout::MINIMUM_EFFORT);
        let pioneer = self.records.number(project, ProjectLayout::PIONEER_EFFORT);
        let scale = minimum + (pioneer - minimum) * power / RESEARCH_SCALE;
        hazard(
            min(effort * RESEARCH_SCALE / scale, 16 * RESEARCH_SCALE),
            self.table,
        )
    }

    fn check_resources(
        &self,
        lab: &ResearchRow,
        project: &RowIndex,
        participants: &LabParticipants,
        effort: u32,
    ) -> u32 {
        let required = self.records.number(project, ProjectLayout::PREREQUISITES);
        let outcomes = self.records.number(project, ProjectLayout::OUTCOMES);
        let mut outcome = code_word::<AttemptOutcome>(AttemptOutcome::Failed);
        if self.state.lab_access(&lab.saved) & required != required
            || self.state.number(&lab.saved, LabState::DISCOVERED) & outcomes == outcomes
            || Code::<ConsentCode>::load(self.records.number(&lab.definition, LabLayout::CONSENT))
                .is(ConsentCode::Withheld)
        {
            outcome = code_word::<AttemptOutcome>(AttemptOutcome::Ineligible);
        }
        for good in 0..Good::COUNT {
            let available =
                self.main
                    .good_value(GoodAccount::Inventory, good as u32 + 1, participants.owner);
            if outcome == code_word::<AttemptOutcome>(AttemptOutcome::Failed)
                && lt(
                    available,
                    ticks(self.records.project_input(project, good), 0),
                )
            {
                outcome = code_word::<AttemptOutcome>(AttemptOutcome::MissingResources);
            }
        }
        if outcome == code_word::<AttemptOutcome>(AttemptOutcome::Failed)
            && lt(
                self.main.value(Field::Time, participants.researcher),
                ticks(effort, 0),
            )
        {
            outcome = code_word::<AttemptOutcome>(AttemptOutcome::NoTime);
        }
        outcome
    }
}
