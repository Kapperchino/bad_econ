use super::{nonlinear::PROBABILITY_SCALE, strikes::STRIKE_SCORE_SPAN, tables::*};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::{codes::code_word, words::lt};
use bad_econ_core::{
    fault::{FaultId, Faults},
    model,
    table::Ref,
};
use bad_econ_domain::research::RESEARCH_SCALE;
use bad_econ_world::host::ResearchMismatch;

#[model]
pub fn audit_labs(row: &Lab, rules: LabRules, mut faults: Faults) {
    let rule = rules.at(Ref::<LabRule>::beside::<Lab>(row.id()));
    let discovered = row.discovered;
    let mastered = row.mastered;
    let permitted = row.permitted;
    let adopted = row.adopted;
    faults.raise(
        const { FaultId::of::<ResearchMismatch>() },
        mastered & !discovered != 0
            || adopted & !(mastered & permitted) != 0
            || permitted != rule.permitted()
            || rule.discovered() & !discovered != 0
            || rule.mastered() & !mastered != 0
            || rule.adopted() & !adopted != 0,
    );
}

#[model]
pub fn audit_projects(row: &Project, mut faults: Faults) {
    faults.raise(
        const { FaultId::of::<ResearchMismatch>() },
        row.exposure > RESEARCH_SCALE
            || row.outcome.bits() > code_word::<AttemptOutcome>(AttemptOutcome::Discovered)
            || row.probability > PROBABILITY_SCALE
            || lt(row.attempts, row.discoveries),
    );
}

#[model]
pub fn audit_machines(row: &Machine, rules: MachineRules, mut faults: Faults) {
    let rule = rules.at(Ref::<MachineRule>::beside::<Machine>(row.id()));
    faults.raise(
        const { FaultId::of::<ResearchMismatch>() },
        row.condition > RESEARCH_SCALE
            || row.maintenance_restoration != 0
            || lt(rule.initial_service(), row.remaining),
    );
}

#[model]
pub fn audit_stocks(row: &Stock, rules: StockRules, mut faults: Faults) {
    let rule = rules.at(Ref::<StockRule>::beside::<Stock>(row.id()));
    faults.raise(
        const { FaultId::of::<ResearchMismatch>() },
        row.stock > rule.capacity(),
    );
}

#[model]
pub fn audit_strikes(row: &Strike, mut faults: Faults) {
    faults.raise(
        const { FaultId::of::<ResearchMismatch>() },
        row.score > STRIKE_SCORE_SPAN
            || row.probability > PROBABILITY_SCALE
            || row.participation.bits()
                > code_word::<StrikeParticipation>(StrikeParticipation::Striking),
    );
}
