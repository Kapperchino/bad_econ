use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::codes::*;
use bad_econ_domain::{ActorKind, Good, codes::WordCode, enterprise::EnterpriseState};

pub type KernelActorKind = Code<ActorKind>;

#[calculation]
pub fn good_word(#[fixed] good: Good) -> u32 {
    const { good.word() }
}

#[calculation]
pub fn good_word_at(index: usize) -> u32 {
    index as u32 + const { Good::ALL[0].word() }
}

#[calculation]
pub trait Trading {
    fn before(&self, #[fixed] code: EnterpriseState) -> bool;
    fn at_least(&self, #[fixed] code: EnterpriseState) -> bool;
    fn is_trading(&self) -> bool;
}

#[calculation]
impl Trading for Code<EnterpriseState> {
    fn before(&self, #[fixed] code: EnterpriseState) -> bool {
        self.bits() < const { code.word() }
    }

    fn at_least(&self, #[fixed] code: EnterpriseState) -> bool {
        self.bits() >= const { code.word() }
    }

    fn is_trading(&self) -> bool {
        self.bits() > code_word::<EnterpriseState>(EnterpriseState::Forming)
            && self.bits() < const { EnterpriseState::Liquidating.word() }
    }
}

#[calculation]
pub trait Kind {
    fn is_household(&self) -> bool;
    fn produces(&self, #[fixed] good: Good) -> bool;
    fn is_trading_firm(&self) -> bool;
    fn produces_staple(&self) -> bool;
}

#[calculation]
impl Kind for Code<ActorKind> {
    fn is_household(&self) -> bool {
        self.bits() == const { ActorKind::HOUSEHOLD_WORD }
    }

    fn produces(&self, #[fixed] good: Good) -> bool {
        self.bits() == const { good.word() }
    }

    fn is_trading_firm(&self) -> bool {
        self.bits() != (const { ActorKind::HOUSEHOLD_WORD })
            && self.is_not(const { ActorKind::Firm(Good::Housing) })
            && self.is_not(const { ActorKind::Firm(Good::Railway) })
    }

    fn produces_staple(&self) -> bool {
        let word = self.bits();
        word == (const { Good::Grain.word() })
            || word == (const { Good::Flour.word() })
            || word == const { Good::Bread.word() }
    }
}
