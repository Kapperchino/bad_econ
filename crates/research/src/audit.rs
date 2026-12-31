use super::{nonlinear::PROBABILITY_SCALE, strikes::STRIKE_SCORE_SPAN, tables::*};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::{codes::code_word, words::lt};
use bad_econ_core::{fault::reject, model, table::Ref};
use bad_econ_domain::research::RESEARCH_SCALE;
use bad_econ_world::host::ResearchMismatch;

#[model]
pub fn audit_labs(row: &Lab, rules: LabRules) {
    let rule = rules.at(Ref::<LabRule>::beside::<Lab>(row.id()));
    let discovered = row.discovered;
    let mastered = row.mastered;
    let permitted = row.permitted;
    let adopted = row.adopted;
    if mastered & !discovered != 0
        || adopted & !(mastered & permitted) != 0
        || permitted != rule.permitted()
        || rule.discovered() & !discovered != 0
        || rule.mastered() & !mastered != 0
        || rule.adopted() & !adopted != 0
    {
        reject::<ResearchMismatch>();
    }
}

#[model]
pub fn audit_projects(row: &Project) {
    if row.exposure > RESEARCH_SCALE
        || row.outcome.bits() > code_word::<AttemptOutcome>(AttemptOutcome::Discovered)
        || row.probability > PROBABILITY_SCALE
        || lt(row.attempts, row.discoveries)
    {
        reject::<ResearchMismatch>();
    }
}

#[model]
pub fn audit_machines(row: &Machine, rules: MachineRules) {
    let rule = rules.at(Ref::<MachineRule>::beside::<Machine>(row.id()));
    if row.condition > RESEARCH_SCALE
        || row.maintenance_restoration != 0
        || lt(rule.initial_service(), row.remaining)
    {
        reject::<ResearchMismatch>();
    }
}

#[model]
pub fn audit_stocks(row: &Stock, rules: StockRules) {
    let rule = rules.at(Ref::<StockRule>::beside::<Stock>(row.id()));
    if row.stock > rule.capacity() {
        reject::<ResearchMismatch>();
    }
}

#[model]
pub fn audit_strikes(row: &Strike) {
    if row.score > STRIKE_SCORE_SPAN
        || row.probability > PROBABILITY_SCALE
        || row.participation.bits()
            > code_word::<StrikeParticipation>(StrikeParticipation::Striking)
    {
        reject::<ResearchMismatch>();
    }
}
