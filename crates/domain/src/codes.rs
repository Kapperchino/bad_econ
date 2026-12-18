use super::Field;
use anyhow::{Result, anyhow};
use serde::Serialize;
use std::{
    fmt,
    marker::PhantomData,
    ops::{Index, IndexMut},
};

pub trait WordCode: Copy + 'static {
    const NAME: &'static str;
    const ALL: &'static [Self];

    fn word(self) -> u32;

    fn decode(word: u32) -> Result<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|code| code.word() == word)
            .ok_or_else(|| anyhow!("unknown {} word {word}", Self::NAME))
    }

    fn decode_wide(word: u64) -> Result<Self> {
        u32::try_from(word)
            .map_err(|_| anyhow!("unknown {} word {word}", Self::NAME))
            .and_then(Self::decode)
    }

    fn optional(word: u64) -> Result<Option<Self>> {
        match word {
            0 => Ok(None),
            word => Self::decode_wide(word).map(Some),
        }
    }
}

pub trait StateCode: WordCode {
    const FIELD: Field;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Counts<E, const N: usize> {
    counts: [u64; N],
    codes: PhantomData<E>,
}

impl<E, const N: usize> Serialize for Counts<E, N> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.counts)
    }
}

impl<E, const N: usize> Counts<E, N> {
    pub fn values(&self) -> impl ExactSizeIterator<Item = &u64> + '_ {
        self.counts.iter()
    }

    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }
}

impl<E, const N: usize> Default for Counts<E, N> {
    fn default() -> Self {
        Self::from([0; N])
    }
}

impl<E, const N: usize> From<[u64; N]> for Counts<E, N> {
    fn from(counts: [u64; N]) -> Self {
        Self {
            counts,
            codes: PhantomData,
        }
    }
}

impl<E, const N: usize> fmt::Debug for Counts<E, N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.counts, formatter)
    }
}

impl<E: WordCode, const N: usize> Index<E> for Counts<E, N> {
    type Output = u64;

    fn index(&self, code: E) -> &u64 {
        &self.counts[position(code)]
    }
}

impl<E: WordCode, const N: usize> IndexMut<E> for Counts<E, N> {
    fn index_mut(&mut self, code: E) -> &mut u64 {
        &mut self.counts[position(code)]
    }
}

fn position<E: WordCode>(code: E) -> usize {
    E::ALL
        .iter()
        .position(|listed| listed.word() == code.word())
        .expect("every code is listed")
}

#[macro_export]
macro_rules! word_codes {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $($(#[$variant_meta:meta])* $variant:ident = $word:expr $(=> $constant:ident)?),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(u32)]
        $vis enum $name {
            $($(#[$variant_meta])* $variant = $word),+
        }

        impl $name {
            pub const ALL: [Self; [$($name::$variant),+].len()] = [$($name::$variant),+];
            $($(pub const $constant: u32 = $name::$variant as u32;)?)+
        }

        impl $crate::codes::WordCode for $name {
            const NAME: &'static str = stringify!($name);
            const ALL: &'static [Self] = &$name::ALL;

            fn word(self) -> u32 {
                self as u32
            }
        }

        impl From<$name> for u32 {
            fn from(code: $name) -> u32 {
                code as u32
            }
        }

        impl From<$name> for u64 {
            fn from(code: $name) -> u64 {
                u64::from(code as u32)
            }
        }

        impl TryFrom<u32> for $name {
            type Error = anyhow::Error;

            fn try_from(word: u32) -> anyhow::Result<Self> {
                <Self as $crate::codes::WordCode>::decode(word)
            }
        }

        impl TryFrom<u64> for $name {
            type Error = anyhow::Error;

            fn try_from(word: u64) -> anyhow::Result<Self> {
                <Self as $crate::codes::WordCode>::decode_wide(word)
            }
        }
    };
}

pub use crate::word_codes;

#[cfg(test)]
mod tests {
    use super::WordCode;
    use crate::{
        ActorKind, AssignedRow, Good, HousingState, LayoutColumn, PerGood, ProductionMethod,
        StateColumn, StateLayout,
        calendar::Month,
        demography::{DeathCause, Occupation, Sex},
        enterprise::{EnterpriseModel, EnterpriseState, FoodAccess},
        finance::LoanStatus,
        industry::Technology,
        labor::{Dispute, EmployerTactic, UnionStanding},
        property::{ProjectStatus, PropertyUse},
    };

    fn round_trip<E: WordCode + PartialEq + std::fmt::Debug>() {
        E::ALL.iter().for_each(|&code| {
            assert_eq!(E::decode(code.word()).unwrap(), code);
            assert_eq!(E::decode_wide(u64::from(code.word())).unwrap(), code);
        });
        let unused = (0..=E::ALL.len() as u32 + 1)
            .find(|word| E::ALL.iter().all(|code| code.word() != *word))
            .unwrap();
        assert!(E::decode(unused).is_err());
        assert!(E::decode_wide(u64::from(u32::MAX) + 1).is_err());
    }

    #[test]
    fn every_word_code_round_trips() {
        round_trip::<Good>();
        round_trip::<EnterpriseState>();
        round_trip::<EnterpriseModel>();
        round_trip::<FoodAccess>();
        round_trip::<HousingState>();
        round_trip::<PropertyUse>();
        round_trip::<ProjectStatus>();
        round_trip::<ProductionMethod>();
        round_trip::<Technology>();
        round_trip::<Month>();
        round_trip::<LoanStatus>();
        round_trip::<DeathCause>();
        round_trip::<Dispute>();
        round_trip::<EmployerTactic>();
        round_trip::<UnionStanding>();
        round_trip::<Sex>();
        round_trip::<Occupation>();
        round_trip::<ActorKind>();
    }

    #[test]
    fn discriminants_keep_their_persisted_words() {
        assert_eq!(
            Good::ALL.map(|good| good.word()),
            std::array::from_fn(|index| index as u32 + 1)
        );
        assert_eq!(u32::from(EnterpriseState::Closed), 4);
        assert_eq!(u32::from(EnterpriseModel::Store), 2);
        assert_eq!(u32::from(PropertyUse::Housing), 1);
        assert_eq!(u32::from(ProductionMethod::MechanizedConstruction), 12);
        assert_eq!(u32::from(Month::December), 12);
        assert_eq!(u32::from(Technology::SewingMachines), 16);
        assert_eq!(ProductionMethod::optional(0).unwrap(), None);
        assert_eq!(Good::optional(3).unwrap(), Some(Good::Bread));
    }

    #[test]
    fn actor_kind_keeps_its_word_and_json_form() {
        assert_eq!(u32::from(ActorKind::Household), 0);
        assert_eq!(
            u32::from(ActorKind::Firm(Good::Railway)),
            Good::Railway as u32
        );
        assert_eq!(
            serde_json::to_string(&ActorKind::Firm(Good::Bread)).unwrap(),
            "3"
        );
        assert_eq!(
            serde_json::from_str::<ActorKind>("0").unwrap(),
            ActorKind::Household
        );
        assert!(serde_json::from_str::<ActorKind>(&(Good::COUNT + 1).to_string()).is_err());
    }

    #[test]
    fn assigned_rows_use_the_one_based_encoding() {
        assert_eq!(AssignedRow::from(0).row(), None);
        assert_eq!(AssignedRow::from(5).row(), Some(4));
        assert_eq!(AssignedRow::from(Some(4)).word(), 5);
        assert_eq!(AssignedRow::from(None).word(), 0);
    }

    #[test]
    fn per_good_serializes_like_an_array() {
        let values = PerGood::from_fn(|good| good.word());
        assert_eq!(
            serde_json::to_string(&values).unwrap(),
            serde_json::to_string(values.as_array()).unwrap()
        );
        assert_eq!(values[Good::Flour], 2);
        let legacy: PerGood<u32> = PerGood::legacy(serde_json::json!([4, 5, 6])).unwrap();
        assert_eq!(
            legacy.values().copied().take(4).collect::<Vec<_>>(),
            [4, 5, 6, 0]
        );
    }

    #[test]
    fn state_columns_match_the_raw_layout() {
        assert_eq!(StateColumn::Inventory(Good::Grain).index(), 1);
        assert_eq!(
            StateColumn::Transit(Good::Bread).index(),
            crate::TRANSIT_FIELDS + 2
        );
        assert_eq!(
            StateLayout::new(4, 0)
                .column(LayoutColumn::Cartage {
                    good: Good::Flour,
                    days: 1
                })
                .get(),
            crate::BASE_FIELDS + (Good::COUNT + 1) * 4 + 1
        );
    }
}
