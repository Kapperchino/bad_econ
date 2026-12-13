use bad_econ_compute::storage::tiles::Words;
use cubecl::prelude::*;
use std::{any::type_name, sync::Arc};

pub trait Fault: 'static {}

pub struct ArithmeticOverflow;
pub struct ArithmeticUnderflow;
pub struct DanglingReference;

impl Fault for ArithmeticOverflow {}
impl Fault for ArithmeticUnderflow {}
impl Fault for DanglingReference {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FaultId {
    name: &'static str,
}

impl FaultId {
    pub fn of<F: Fault>() -> Self {
        Self {
            name: type_name::<F>(),
        }
    }

    pub fn name(self) -> &'static str {
        self.name
            .rsplit_once("::")
            .map_or(self.name, |(_, name)| name)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FaultKinds {
    kinds: Arc<[FaultId]>,
    base: u32,
}

impl FaultKinds {
    pub fn new(declared: impl IntoIterator<Item = FaultId>) -> Self {
        let mut kinds = [
            FaultId::of::<ArithmeticOverflow>(),
            FaultId::of::<ArithmeticUnderflow>(),
            FaultId::of::<DanglingReference>(),
        ]
        .into_iter()
        .chain(declared)
        .collect::<Vec<_>>();
        kinds.sort_unstable();
        kinds.dedup();
        Self {
            kinds: kinds.into(),
            base: 0,
        }
    }

    pub fn mapped(base: usize, kinds: impl IntoIterator<Item = FaultId>) -> Self {
        Self {
            kinds: kinds.into_iter().collect(),
            base: base as u32,
        }
    }

    pub fn words(&self) -> usize {
        self.kinds.len()
    }

    fn kind(&self, fault: FaultId) -> u32 {
        self.kinds
            .iter()
            .position(|kind| *kind == fault)
            .unwrap_or_else(|| panic!("{} was never declared", fault.name())) as u32
    }

    fn word(&self, fault: FaultId) -> u32 {
        self.base + self.kind(fault)
    }

    pub fn raised(&self, words: &[u32]) -> Vec<FaultId> {
        self.kinds
            .iter()
            .zip(words.iter().skip(self.base as usize))
            .filter(|(_, word)| **word != 0)
            .map(|(kind, _)| *kind)
            .collect()
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct Faults {
    words: Words,
    #[cube(comptime)]
    kinds: FaultKinds,
}

impl FaultsLaunch {
    pub fn bound(words: <Words as LaunchArg>::RuntimeArg, kinds: FaultKinds) -> Self {
        Self { words, kinds }
    }
}

#[cube]
impl Faults {
    pub fn raise(&mut self, #[comptime] fault: FaultId, condition: bool) {
        if condition {
            self.words.set(
                comptime!(self.kinds.word(fault)),
                comptime!(1u32 << self.kinds.kind(fault)),
            );
        }
    }
}
