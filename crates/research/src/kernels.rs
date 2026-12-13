use super::{
    access::ResearchStore,
    capacity::Capacity,
    monitor::{Auditor, Tally},
    projects::{Laboratories, Trials},
};
use bad_econ_compute::{storage::tiles::Words, system::Members};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::{codes::word_codes, research::RESEARCH_SCALE};
use bad_econ_world::{
    host::{Books, Control},
    tables::actor,
};
use cubecl::prelude::*;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttemptOutcome {
    Idle = 0,
    Ineligible = 1,
    MissingResources = 2,
    NoTime = 3,
    Failed = 4,
    Discovered = 5,
}
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrikeParticipation {
    Working = 0,
    Striking = 1,
}
}

pub(super) const STRIKE_BIAS: u32 = 1500;
const STRIKE_PRESSURE_WEIGHT: u32 = 6;
const STRIKE_DETERRENT_WEIGHT: u32 = 3;
pub(super) const STRIKE_SCORE_OFFSET: i32 =
    (STRIKE_DETERRENT_WEIGHT * RESEARCH_SCALE + STRIKE_BIAS) as i32;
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

#[derive(CubeType, CubeLaunch)]
pub(super) struct TrialInput {
    pub store: ResearchStore,
    pub table: Words,
    pub samples: Words,
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SummaryInput {
    pub store: ResearchStore,
    pub output: Words,
    pub shards: u32,
}

#[system(threads)]
#[access(
    reads(Actor::unscaled_produced),
    writes(
        Actor::active_method,
        Actor::first_input,
        Actor::input_ticks,
        Actor::labor_minutes,
        Actor::mill_steam_access,
        Actor::output_ticks,
        Actor::second_input
    )
)]
pub(super) fn open_research(books: Books, store: Config<ResearchStore>, members: Members) {
    let id = members.item as usize;
    let mut laboratories = Laboratories::new(&books, &store.value);
    let mut capacity = Capacity::new(&books, &store.value);
    laboratories.select_method(id);
    capacity.open_machine(id);
    capacity.open_stock(id);
    laboratories.open_project(id);
}

#[system(threads)]
#[access(writes(Actor::plan, Actor::slots))]
pub(super) fn require_mastered_methods(
    books: Books,
    store: Config<ResearchStore>,
    members: Members,
) {
    Laboratories::new(&books, &store.value).production_readiness(members.item as usize);
}

#[system(threads)]
#[access(writes(Actor::plan, Actor::slots))]
pub(super) fn cap_machine_plans(books: Books, store: Config<ResearchStore>, members: Members) {
    Capacity::new(&books, &store.value).machine_capacity(members.item as usize);
}

#[system(threads)]
#[access(writes(Actor::plan, Actor::slots))]
pub(super) fn cap_extraction_plans(books: Books, store: Config<ResearchStore>, members: Members) {
    Capacity::new(&books, &store.value).stock_capacity(members.item as usize);
}

#[system(threads)]
#[access(writes(Actor::time))]
pub(super) fn call_strikes(books: Books, input: Config<TrialInput>, members: Members) {
    Trials::new(&books, &input.value).strike(members.item as usize);
}

#[system(threads)]
#[access(writes(Actor::inventory))]
pub(super) fn maintain_machines(
    books: Books,
    mut control: Control,
    store: Config<ResearchStore>,
    members: Members,
) {
    Capacity::new(&books, &store.value).maintain(members.item as usize, &mut control.words);
}

#[system(threads)]
#[access(writes(Actor::inventory, Actor::research_minutes, Actor::time))]
pub(super) fn attempt_discoveries(
    books: Books,
    mut control: Control,
    input: Config<TrialInput>,
    members: Members,
) {
    Trials::new(&books, &input.value).research(members.item as usize, &mut control.words);
}

#[system(threads)]
#[access(reads(Actor::plan, Actor::slots))]
pub(super) fn wear_machines(
    books: Books,
    mut control: Control,
    store: Config<ResearchStore>,
    members: Members,
) {
    Capacity::new(&books, &store.value).close_machine(members.item as usize, &mut control.words);
}

#[system(threads)]
#[access(reads(Actor::plan, Actor::slots))]
pub(super) fn regrow_stocks(
    books: Books,
    mut control: Control,
    store: Config<ResearchStore>,
    members: Members,
) {
    Capacity::new(&books, &store.value).close_stock(members.item as usize, &mut control.words);
}

#[system(threads)]
pub(super) fn summarize_research(
    mut control: Control,
    input: Config<SummaryInput>,
    members: Members,
) {
    Tally::new(&input.value).summarize(members.item as usize, &mut control.words);
}

#[system(threads)]
pub(super) fn audit_research(mut control: Control, store: Config<ResearchStore>, members: Members) {
    Auditor::new(&store.value).audit(members.item as usize, &mut control.words);
}
