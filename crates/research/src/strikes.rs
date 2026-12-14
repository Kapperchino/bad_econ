use super::{
    nonlinear::{PROBABILITY_SCALE, sigmoid},
    tables::*,
};
use bad_econ_compute::storage::{codes::Code, words::zero};
use bad_econ_core::{system, system::Res, table::Ref};
use bad_econ_domain::research::RESEARCH_SCALE;
use bad_econ_world::tables::{Actors, actor};
use cubecl::prelude::*;

const STRIKE_BIAS: u32 = 1500;
const STRIKE_PRESSURE_WEIGHT: u32 = 6;
const STRIKE_DETERRENT_WEIGHT: u32 = 3;
const STRIKE_SCORE_OFFSET: i32 = (STRIKE_DETERRENT_WEIGHT * RESEARCH_SCALE + STRIKE_BIAS) as i32;
pub(super) const STRIKE_SCORE_SPAN: u32 =
    STRIKE_SCORE_OFFSET as u32 + STRIKE_PRESSURE_WEIGHT * RESEARCH_SCALE - STRIKE_BIAS;
const _: () = assert!(STRIKE_SCORE_OFFSET == 4500 && STRIKE_SCORE_SPAN == 9000);

#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrikeScore {
    word: u32,
}

impl StrikeScore {
    pub fn stored(word: u32) -> Self {
        Self { word }
    }

    pub fn signed(self) -> i32 {
        self.word as i32 - STRIKE_SCORE_OFFSET
    }
}

#[cube]
impl StrikeScore {
    pub fn encode(score: i32) -> StrikeScore {
        StrikeScore {
            word: u32::cast_from(score + STRIKE_SCORE_OFFSET),
        }
    }

    pub fn word(&self) -> u32 {
        self.word
    }
}

#[system(over = Strike)]
#[access(
    reads(
        StrikeRule::cost,
        StrikeRule::efficacy,
        StrikeRule::grievance,
        StrikeRule::household,
        StrikeRule::peers,
        StrikeRule::risk,
        StrikeRule::solidarity,
        StrikeRule::trust
    ),
    writes(score, probability, participation, Actor::time)
)]
pub fn call_strikes(
    mut row: StrikeRow,
    rules: StrikeRules,
    actors: Actors,
    hazards: Res<HazardTable>,
    samples: Res<StrikeSamples>,
) {
    let rule = rules.at(Ref::<StrikeRule>::beside::<Strike>(row.id()));
    let positive =
        2 * rule.grievance() + rule.solidarity() + rule.trust() + rule.efficacy() + rule.peers();
    let negative = 2 * rule.cost() + rule.risk() + STRIKE_BIAS;
    let score = i32::cast_from(positive) - i32::cast_from(negative);
    let probability = sigmoid(score, &hazards.get().words());
    let participation = Code::<StrikeParticipation>::select(
        samples.get().value(row.id().row()) < probability as f32 / PROBABILITY_SCALE as f32,
        Code::<StrikeParticipation>::of(StrikeParticipation::Striking),
        Code::<StrikeParticipation>::of(StrikeParticipation::Working),
    );
    row.set_score(StrikeScore::encode(score).word());
    row.set_probability(probability);
    row.set_participation(participation);
    if participation.is(StrikeParticipation::Striking) {
        actors.claim(rule.household()).set_time(zero());
    }
}
