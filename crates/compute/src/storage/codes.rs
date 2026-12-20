use super::layout::NO_ACTOR;
use bad_econ_words::codes::WordCode;
use cubecl::prelude::*;
use std::marker::PhantomData;

#[cube]
pub fn code_word<E: WordCode>(#[comptime] code: E) -> u32 {
    comptime!(code.word())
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
