use super::layout::NO_ACTOR;
use crate::domain::codes::{OrderedCode, WordCode, word_codes};
use crate::domain::{ActorKind, Field, Good};
use crate::domain::{finance::Consent, research::ResearchConsent};
use cubecl::prelude::*;
use std::marker::PhantomData;

#[cube]
pub fn code_word<E: WordCode>(#[comptime] code: E) -> u32 {
    comptime!(code.word())
}

#[cube]
pub fn good_word(#[comptime] good: Good) -> u32 {
    comptime!(good.word())
}

#[cube]
pub fn no_actor() -> u32 {
    u32::new(comptime!(i64::from(NO_ACTOR)))
}

#[cube]
pub fn max_word() -> u32 {
    u32::new(comptime!(i64::from(u32::MAX)))
}

#[cube]
pub fn assigned_row(assignment: u32) -> u32 {
    max(assignment, 1) - 1
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Code<E: WordCode> {
    bits: u32,
    #[cube(comptime)]
    code: PhantomData<E>,
}

#[cube]
impl<E: WordCode> Code<E> {
    pub fn load(bits: u32) -> Code<E> {
        Code::<E> {
            bits,
            code: PhantomData,
        }
    }

    pub fn of(#[comptime] code: E) -> Code<E> {
        Code::<E> {
            bits: comptime!(code.word()),
            code: PhantomData,
        }
    }

    pub fn bits(&self) -> u32 {
        self.bits
    }

    pub fn is(&self, #[comptime] code: E) -> bool {
        self.bits == comptime!(code.word())
    }

    pub fn is_not(&self, #[comptime] code: E) -> bool {
        self.bits != comptime!(code.word())
    }

    pub fn set(&mut self, #[comptime] code: E) {
        self.bits = comptime!(code.word());
    }

    pub fn select(condition: bool, then: Code<E>, otherwise: Code<E>) -> Code<E> {
        Code::<E>::load(select(condition, then.bits, otherwise.bits))
    }
}

#[cube]
impl<E: OrderedCode> Code<E> {
    pub fn before(&self, #[comptime] code: E) -> bool {
        self.bits < comptime!(code.word())
    }

    pub fn at_least(&self, #[comptime] code: E) -> bool {
        self.bits >= comptime!(code.word())
    }
}

pub type KernelActorKind = Code<ActorKind>;

#[cube]
impl Code<ActorKind> {
    pub fn is_household(&self) -> bool {
        self.bits == comptime!(ActorKind::HOUSEHOLD_WORD)
    }

    pub fn produces(&self, #[comptime] good: Good) -> bool {
        self.bits == comptime!(good.word())
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsentCode {
    Withheld = 0,
    Granted = 1,
}
}

impl From<Consent> for ConsentCode {
    fn from(consent: Consent) -> Self {
        match consent {
            Consent::Granted => Self::Granted,
            Consent::Withheld => Self::Withheld,
        }
    }
}

impl From<ResearchConsent> for ConsentCode {
    fn from(consent: ResearchConsent) -> Self {
        match consent {
            ResearchConsent::Granted => Self::Granted,
            ResearchConsent::Withheld => Self::Withheld,
        }
    }
}

#[cube]
pub fn field_word(#[comptime] field: Field) -> u32 {
    comptime!(field as u32)
}
