use crate::flags::SEARCHES_WORD;
use crate::*;
use bad_econ_compute::storage::flags::LATCH_WORD;
use bad_econ_core::{system, system::Config};
use bad_econ_world::host::{Books, Control, EconomyHost};

pub mod quotes;
mod success;

pub use success::{assemble_successes, mark_order};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum SearchStage {
    Propose,
    Compact,
}

#[derive(CubeType, CubeLaunch)]
pub struct SearchInput {
    pub proposals: Words,
    pub successes: Box<[u32]>,
    pub scratch: Words,
    pub parameters: EconomyParameters,
}

impl SearchInputLaunch {
    pub fn launch(self, host: &EconomyHost<'_>, tiling: Tiling, stage: SearchStage) {
        match stage {
            SearchStage::Propose => host.dispatch(propose_orders, tiling, self),
            SearchStage::Compact => host.dispatch(compact_matched_orders, tiling, self),
        }
    }
}

#[derive(CubeType)]
struct MarketSearch {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    proposals: Words,
    successes: Box<[u32]>,
    scratch: Words,
    control: Box<[u32]>,
    parameters: EconomyParameters,
}

#[cube]
impl MarketSearch {
    fn open(books: Books, control: Control, input: SearchInput) -> MarketSearch {
        let mut config = books.config;
        let mut parameters = input.parameters;
        parameters.refresh(&mut config);
        MarketSearch {
            state: books.words,
            actors: books.actors,
            config,
            proposals: input.proposals,
            successes: input.successes,
            scratch: input.scratch,
            control: control.words,
            parameters,
        }
    }

    fn running(&self) -> bool {
        self.control[LATCH_WORD] == 0
    }
}

#[system(threads)]
fn propose_orders(books: Books, control: Control, input: Config<SearchInput>, members: Members) {
    let mut search = MarketSearch::open(books, control, input.value);
    let actor = members.item;
    let actors = search.config.actors;
    if search.running() && actor < actors {
        if actor == 0 {
            search.control[SEARCHES_WORD] = actors;
        }
        let economy = EconomyView::new(&search.state, &search.actors, &search.config);
        let proposal = match comptime!(search.parameters.market) {
            MarketFlag::Labor => employment::retained_job(&economy, &mut search.control, actor),
            _ => MarketProposal::payroll(&economy, actor),
        };
        proposal.store(&mut search.proposals, actor);
        KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
            &mut search.scratch,
            scratch_slot(ScratchRegion::Statuses, actors, actor),
        );
        mark_order(
            actors,
            &mut search.successes,
            &search.parameters,
            actor,
            u32::cast_from(proposal.peer != NO_ACTOR),
        );
    }
}

#[system(threads)]
fn compact_matched_orders(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let mut search = MarketSearch::open(books, control, input.value);
    let faults = KernelFaults::load(&search.control);
    if search.running() && faults.is_empty() {
        success::compact(
            &search.proposals,
            &search.successes,
            &mut search.scratch,
            &mut search.control,
            &search.parameters,
            members.item,
        );
    }
}
