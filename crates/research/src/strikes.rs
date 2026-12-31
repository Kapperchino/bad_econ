use super::{
    nonlinear::{PROBABILITY_SCALE, sigmoid},
    tables::*,
};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::{codes::Code, words::zero};
use bad_econ_core::{lookup::Lookup, model, system::Res, table::Ref};
use bad_econ_domain::research::RESEARCH_SCALE;
use bad_econ_world::tables::Actors;

const STRIKE_BIAS: u32 = 1500;
const STRIKE_PRESSURE_WEIGHT: u32 = 6;
const STRIKE_DETERRENT_WEIGHT: u32 = 3;
const STRIKE_SCORE_OFFSET: i32 = (STRIKE_DETERRENT_WEIGHT * RESEARCH_SCALE + STRIKE_BIAS) as i32;
pub(super) const STRIKE_SCORE_SPAN: u32 =
    STRIKE_SCORE_OFFSET as u32 + STRIKE_PRESSURE_WEIGHT * RESEARCH_SCALE - STRIKE_BIAS;
const _: () = assert!(STRIKE_SCORE_OFFSET == 4500 && STRIKE_SCORE_SPAN == 9000);

#[model]
pub fn call_strikes(
    row: &mut Strike,
    rules: StrikeRules,
    actors: Actors,
    hazards: Hazards,
    samples: Res<Lookup<Walkouts>>,
) {
    let rule = rules.at(Ref::<StrikeRule>::beside::<Strike>(row.id()));
    let positive =
        2 * rule.grievance() + rule.solidarity() + rule.trust() + rule.efficacy() + rule.peers();
    let negative = 2 * rule.cost() + rule.risk() + STRIKE_BIAS;
    let score = (positive as i32) - (negative as i32);
    let probability = sigmoid(score, &hazards);
    let participation = Code::<StrikeParticipation>::select(
        samples.get().at(row.id().row()) < probability as f32 / PROBABILITY_SCALE as f32,
        Code::<StrikeParticipation>::of(StrikeParticipation::Striking),
        Code::<StrikeParticipation>::of(StrikeParticipation::Working),
    );
    row.score = (score + STRIKE_SCORE_OFFSET) as u32;
    row.probability = probability;
    row.participation = participation;
    if participation.is(StrikeParticipation::Striking) {
        actors.claim(rule.household()).set_time(zero());
    }
}
