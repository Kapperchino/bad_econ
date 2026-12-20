pub use bad_econ_compute::system::{Fault, FaultId};

use crate::{gift::GiftOutOfRange, table::Unlisted};
use bad_econ_compute::{
    storage::tiles::Words,
    system::{ResourceTouch, Sharing, StandIn, StandIns, SystemParam, Unit, touch_fault},
};
use cubecl::prelude::*;
use std::{ops::Range, sync::Arc};

pub struct ArithmeticOverflow;
pub struct ArithmeticUnderflow;
pub struct DanglingReference;

impl Fault for ArithmeticOverflow {}
impl Fault for ArithmeticUnderflow {}
impl Fault for DanglingReference {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Alias {
    fault: FaultId,
    recorded: FaultId,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FaultKinds {
    kinds: Arc<[FaultId]>,
    aliases: Arc<[Alias]>,
    base: u32,
    unlisted: Unlisted,
}

impl FaultKinds {
    fn assumed() -> Self {
        Self {
            unlisted: Unlisted::Assumed,
            ..Self::mapped(0, [])
        }
    }

    pub fn new(declared: impl IntoIterator<Item = FaultId>) -> Self {
        let mut kinds = [
            FaultId::of::<ArithmeticOverflow>(),
            FaultId::of::<ArithmeticUnderflow>(),
            FaultId::of::<DanglingReference>(),
            FaultId::of::<GiftOutOfRange>(),
        ]
        .into_iter()
        .chain(declared)
        .collect::<Vec<_>>();
        kinds.sort_unstable();
        kinds.dedup();
        Self {
            kinds: kinds.into(),
            aliases: Arc::default(),
            base: 0,
            unlisted: Unlisted::Refused,
        }
    }

    pub fn mapped(base: usize, kinds: impl IntoIterator<Item = FaultId>) -> Self {
        Self {
            kinds: kinds.into_iter().collect(),
            aliases: Arc::default(),
            base: base as u32,
            unlisted: Unlisted::Refused,
        }
    }

    pub fn recording(self, fault: FaultId, recorded: FaultId) -> Self {
        Self {
            aliases: self
                .aliases
                .iter()
                .copied()
                .chain([Alias { fault, recorded }])
                .collect(),
            ..self
        }
    }

    pub fn words(&self) -> usize {
        self.kinds.len()
    }

    pub fn span(&self) -> Range<usize> {
        let base = self.base as usize;
        base..base + self.words()
    }

    fn kind(&self, fault: FaultId) -> u32 {
        let fault = self
            .aliases
            .iter()
            .find(|alias| alias.fault == fault)
            .map_or(fault, |alias| alias.recorded);
        let listed = self.kinds.iter().position(|kind| *kind == fault);
        match (listed, self.unlisted) {
            (Some(kind), _) => kind as u32,
            (None, Unlisted::Assumed) => 0,
            (None, Unlisted::Refused) => panic!("{} was never declared", fault.name()),
        }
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
        comptime!(touch_fault(fault));
        if condition {
            self.words.set(
                comptime!(self.kinds.word(fault)),
                comptime!(1u32 << self.kinds.kind(fault)),
            );
        }
    }
}

impl Faults {
    pub fn stand_in() -> StandIn {
        StandIn::new::<Self>(
            "",
            FaultsCompilationArg {
                words: Words::standing(),
                kinds: FaultKinds::assumed(),
            },
        )
    }
}

impl SystemParam for Faults {
    fn stand_ins() -> StandIns {
        StandIns::Known(vec![Self::stand_in()])
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        unit.arguments.read::<Faults>("").clone()
    }
}

#[derive(CubeType)]
pub struct FaultWords {
    pub words: Box<[u32]>,
}

impl FaultWords {
    pub fn touched(sharing: Sharing) -> ResourceTouch {
        ResourceTouch::standing("fault_words", sharing)
    }
}

impl SystemParam for FaultWords {
    fn resources() -> Vec<ResourceTouch> {
        vec![Self::touched(Sharing::Commute)]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let faults = unit.arguments.read::<Faults>("");
        FaultWordsExpand {
            words: faults.words.__expand_slice_method(unit.scope),
        }
    }
}
