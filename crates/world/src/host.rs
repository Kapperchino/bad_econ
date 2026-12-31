pub use bad_econ_core::fault::FaultWords as Control;
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::flags::{
    FAULT_KINDS, FAULT_WORD, FaultFlags, KernelFaults, OUTGROWN_WORD,
};
use bad_econ_core::{
    fault::{
        ArithmeticOverflow, ArithmeticUnderflow, ColumnOutgrown, DanglingReference, DoubleClaim,
        Fault, FaultId, FaultKinds, Faults,
    },
    gift::GiftOutOfRange,
    table::SeatsExhausted,
};

macro_rules! faults {
    ($($fault:ident),+ $(,)?) => {
        $(
            pub struct $fault;

            impl Fault for $fault {}
        )+

        fn flagged() -> [FaultId; FAULT_KINDS] {
            [
                FaultId::of::<ArithmeticOverflow>(),
                $(FaultId::of::<$fault>(),)+
                FaultId::of::<DoubleClaim>(),
                FaultId::of::<SeatsExhausted>(),
                FaultId::of::<ColumnOutgrown>(),
            ]
        }

        const _: () = assert!(OUTGROWN_WORD == FAULT_WORD + FAULT_KINDS);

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

#[calculation]
pub fn raise(faults: &mut Faults, raised: KernelFaults) {
    let overflow = const { FaultFlags::ARITHMETIC_OVERFLOW.bits() };
    let invalid = const { FaultFlags::INVALID_COORDINATE.bits() };
    faults.raise(
        const { FaultId::of::<ArithmeticOverflow>() },
        raised.bits() & overflow != 0,
    );
    faults.raise(
        const { FaultId::of::<InvalidCoordinate>() },
        raised.bits() & invalid != 0,
    );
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
            FaultFlags::DOUBLE_CLAIM,
            FaultFlags::SEATS_EXHAUSTED,
            FaultFlags::COLUMN_OUTGROWN,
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
