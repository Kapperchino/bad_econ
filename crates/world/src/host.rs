use crate::{
    configuration::{EconomyConfig, EconomyTerms},
    tables::{Actor, MarketTerms, Profiles},
};
use bad_econ_compute::storage::{
    flags::{FAULT_KINDS, FAULT_WORD, FaultFlags, KernelFaults},
    tiles::Words,
};
use bad_econ_compute::system::{AccessScope, CONFIG_LABEL, ResourceTouch, Sharing, View};
pub use bad_econ_core::fault::FaultWords as Control;
use bad_econ_core::table::Reading;
use bad_econ_core::{
    fault::{
        ArithmeticOverflow, ArithmeticUnderflow, DanglingReference, Fault, FaultId, FaultKinds,
        Faults,
    },
    gift::GiftOutOfRange,
    system::{SystemParam, Unit},
    table::TableName,
};
use cubecl::prelude::*;

macro_rules! faults {
    ($($fault:ident),+ $(,)?) => {
        $(
            pub struct $fault;

            impl Fault for $fault {}
        )+

        fn flagged() -> [FaultId; FAULT_KINDS] {
            [
                FaultId::of::<ArithmeticOverflow>(),
                $(FaultId::of::<$fault>()),+
            ]
        }

        pub(crate) fn fault_kinds() -> FaultKinds {
            FaultKinds::mapped(FAULT_WORD, flagged())
            .recording(
                FaultId::of::<ArithmeticUnderflow>(),
                FaultId::of::<ArithmeticOverflow>(),
            )
            .recording(
                FaultId::of::<GiftOutOfRange>(),
                FaultId::of::<ArithmeticOverflow>(),
            )
            .recording(
                FaultId::of::<DanglingReference>(),
                FaultId::of::<InvalidCoordinate>(),
            )
        }
    };
}

faults!(
    InvalidCoordinate,
    TransitUnderflow,
    TransitMismatch,
    UnsettledCommitments,
    PayrollMismatch,
    ResearchMismatch,
    PropertyCapacity,
);

#[cube]
pub fn raise(faults: &mut Faults, raised: KernelFaults) {
    let overflow = comptime!(FaultFlags::ARITHMETIC_OVERFLOW.bits());
    let invalid = comptime!(FaultFlags::INVALID_COORDINATE.bits());
    faults.raise(
        comptime!(FaultId::of::<ArithmeticOverflow>()),
        raised.bits() & overflow != 0,
    );
    faults.raise(
        comptime!(FaultId::of::<InvalidCoordinate>()),
        raised.bits() & invalid != 0,
    );
}

#[derive(CubeType)]
pub struct Books {
    pub words: Words,
    pub profiles: Profiles<Reading>,
    pub config: EconomyConfig,
}

#[cube]
impl Books {
    pub fn firm(&self, row: u32) -> u32 {
        self.config.shape().first_firm + row
    }

    pub fn later(&self, row: u32) -> u32 {
        self.config.first_firm + row
    }
}

impl SystemParam for Books {
    const VIEW: View = View::Raw;

    fn tables() -> Vec<&'static str> {
        [
            vec![Actor::NAME],
            <Profiles<Reading> as SystemParam>::tables(),
            <MarketTerms<Reading> as SystemParam>::tables(),
        ]
        .concat()
    }

    fn opened() -> Vec<&'static str> {
        [
            <Profiles<Reading> as SystemParam>::opened(),
            <MarketTerms<Reading> as SystemParam>::opened(),
        ]
        .concat()
    }

    fn loose(scope: &dyn Fn(View) -> AccessScope) -> Vec<&'static str> {
        scope(Self::VIEW).loose(vec![Actor::NAME])
    }

    fn resources() -> Vec<ResourceTouch> {
        vec![ResourceTouch::of::<EconomyTerms>(Sharing::Read)]
    }

    fn fetch(unit: &Unit<'_>) -> BooksExpand {
        let arguments = unit.arguments;
        BooksExpand {
            words: arguments.read::<Words>(Actor::NAME).clone_unchecked(),
            profiles: <Profiles<Reading> as SystemParam>::fetch(unit),
            config: EconomyConfig::__expand_new(
                unit.scope,
                <MarketTerms<Reading> as SystemParam>::fetch(unit),
                arguments
                    .read::<EconomyTerms>(CONFIG_LABEL)
                    .clone_unchecked(),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_fault_is_reported_under_its_own_name() {
        let flags = [
            FaultFlags::ARITHMETIC_OVERFLOW,
            FaultFlags::INVALID_COORDINATE,
            FaultFlags::TRANSIT_UNDERFLOW,
            FaultFlags::TRANSIT_MISMATCH,
            FaultFlags::UNSETTLED_COMMITMENTS,
            FaultFlags::PAYROLL_MISMATCH,
            FaultFlags::RESEARCH_MISMATCH,
            FaultFlags::PROPERTY_CAPACITY,
        ];
        flags.into_iter().zip(flagged()).for_each(|(flag, fault)| {
            let words = [vec![0; FAULT_WORD], flag.words().to_vec()].concat();
            assert_eq!(fault_kinds().raised(&words), [fault]);
            assert_eq!(
                flag.iter_names().map(|(name, _)| name).collect::<String>(),
                fault
                    .name()
                    .chars()
                    .enumerate()
                    .flat_map(|(at, letter)| {
                        let gap = (at > 0 && letter.is_uppercase()).then_some('_');
                        gap.into_iter().chain([letter.to_ascii_uppercase()])
                    })
                    .collect::<String>()
            );
        });
    }
}
