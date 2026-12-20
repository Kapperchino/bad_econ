use bad_econ_compute::storage::codes::{Code, CodeExpand, code_word};
use bad_econ_domain::{ActorKind, Good, codes::WordCode, enterprise::EnterpriseState};
use cubecl::prelude::*;

pub type KernelActorKind = Code<ActorKind>;

#[cube]
pub fn good_word(#[comptime] good: Good) -> u32 {
    comptime!(good.word())
}

#[cube]
pub fn good_word_at(index: usize) -> u32 {
    index as u32 + comptime!(Good::ALL[0].word())
}

#[cube]
pub trait Trading {
    fn before(&self, #[comptime] code: EnterpriseState) -> bool;
    fn at_least(&self, #[comptime] code: EnterpriseState) -> bool;
    fn is_trading(&self) -> bool;
}

#[cube]
impl Trading for Code<EnterpriseState> {
    fn before(&self, #[comptime] code: EnterpriseState) -> bool {
        self.bits() < comptime!(code.word())
    }

    fn at_least(&self, #[comptime] code: EnterpriseState) -> bool {
        self.bits() >= comptime!(code.word())
    }

    fn is_trading(&self) -> bool {
        self.bits() > code_word::<EnterpriseState>(EnterpriseState::Forming)
            && self.bits() < comptime!(EnterpriseState::Liquidating.word())
    }
}

#[cube]
pub trait Kind {
    fn is_household(&self) -> bool;
    fn produces(&self, #[comptime] good: Good) -> bool;
    fn is_trading_firm(&self) -> bool;
    fn produces_staple(&self) -> bool;
}

#[cube]
impl Kind for Code<ActorKind> {
    fn is_household(&self) -> bool {
        self.bits() == comptime!(ActorKind::HOUSEHOLD_WORD)
    }

    fn produces(&self, #[comptime] good: Good) -> bool {
        self.bits() == comptime!(good.word())
    }

    fn is_trading_firm(&self) -> bool {
        self.bits() != comptime!(ActorKind::HOUSEHOLD_WORD)
            && self.is_not(comptime!(ActorKind::Firm(Good::Housing)))
            && self.is_not(comptime!(ActorKind::Firm(Good::Railway)))
    }

    fn produces_staple(&self) -> bool {
        let word = self.bits();
        word == comptime!(Good::Grain.word())
            || word == comptime!(Good::Flour.word())
            || word == comptime!(Good::Bread.word())
    }
}
