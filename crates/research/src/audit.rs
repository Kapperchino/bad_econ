use super::{nonlinear::PROBABILITY_SCALE, strikes::STRIKE_SCORE_SPAN, tables::*};
use bad_econ_compute::storage::{codes::code_word, words::lt};
use bad_econ_core::{
    fault::{FaultId, Faults},
    system,
    table::Ref,
};
use bad_econ_domain::research::RESEARCH_SCALE;
use bad_econ_world::host::ResearchMismatch;
use cubecl::prelude::*;

#[system(over = Lab)]
pub fn audit_labs(row: LabRow, rules: LabRules, mut faults: Faults) {
    let rule = rules.at(Ref::<LabRule>::beside::<Lab>(row.id()));
    let discovered = row.discovered();
    let mastered = row.mastered();
    let permitted = row.permitted();
    let adopted = row.adopted();
    faults.raise(
        comptime!(FaultId::of::<ResearchMismatch>()),
        mastered & !discovered != 0
            || adopted & !(mastered & permitted) != 0
            || permitted != rule.permitted()
            || rule.discovered() & !discovered != 0
            || rule.mastered() & !mastered != 0
            || rule.adopted() & !adopted != 0,
    );
}

#[system(over = Project)]
pub fn audit_projects(row: ProjectRow, mut faults: Faults) {
    faults.raise(
        comptime!(FaultId::of::<ResearchMismatch>()),
        row.exposure() > RESEARCH_SCALE
            || row.outcome().bits() > code_word::<AttemptOutcome>(AttemptOutcome::Discovered)
            || row.probability() > PROBABILITY_SCALE
            || lt(row.attempts(), row.discoveries()),
    );
}

#[system(over = Machine)]
pub fn audit_machines(row: MachineRow, rules: MachineRules, mut faults: Faults) {
    let rule = rules.at(Ref::<MachineRule>::beside::<Machine>(row.id()));
    faults.raise(
        comptime!(FaultId::of::<ResearchMismatch>()),
        row.condition() > RESEARCH_SCALE
            || row.maintenance_restoration() != 0
            || lt(rule.initial_service(), row.remaining()),
    );
}

#[system(over = Stock)]
pub fn audit_stocks(row: StockRow, rules: StockRules, mut faults: Faults) {
    let rule = rules.at(Ref::<StockRule>::beside::<Stock>(row.id()));
    faults.raise(
        comptime!(FaultId::of::<ResearchMismatch>()),
        row.stock() > rule.capacity(),
    );
}

#[system(over = Strike)]
pub fn audit_strikes(row: StrikeRow, mut faults: Faults) {
    faults.raise(
        comptime!(FaultId::of::<ResearchMismatch>()),
        row.score() > STRIKE_SCORE_SPAN
            || row.probability() > PROBABILITY_SCALE
            || row.participation().bits()
                > code_word::<StrikeParticipation>(StrikeParticipation::Striking),
    );
}
