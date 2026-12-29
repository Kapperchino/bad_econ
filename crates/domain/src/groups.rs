use super::{
    Field, Position, ScenarioConfig,
    codes::{StateCode, word_codes},
};
use bad_econ_words::attributes::attributes;
use serde::{Deserialize, Serialize};
use std::{
    num::{NonZeroU32, ParseIntError},
    str::FromStr,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "Written", into = "Written")]
pub struct GroupTarget(NonZeroU32);

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Ungrouped {
    Each,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(untagged)]
enum Written {
    Alone(Ungrouped),
    Groups(NonZeroU32),
}

impl From<Written> for GroupTarget {
    fn from(written: Written) -> Self {
        match written {
            Written::Alone(Ungrouped::Each) => Self::EACH,
            Written::Groups(groups) => Self(groups),
        }
    }
}

impl From<GroupTarget> for Written {
    fn from(target: GroupTarget) -> Self {
        match target {
            GroupTarget::EACH => Self::Alone(Ungrouped::Each),
            GroupTarget(groups) => Self::Groups(groups),
        }
    }
}

impl GroupTarget {
    pub const EACH: Self = Self(NonZeroU32::MAX);
    pub const USUAL_SIZE: u32 = 10;
    pub const USUAL_ORDERS: Self = Self(NonZeroU32::new(40_000).expect("people place orders"));
    const VACANT_SHARE: u32 = 16;

    pub fn usual(people: u32) -> Self {
        Self::averaging(people, Self::USUAL_SIZE)
    }

    pub fn averaging(people: u32, size: u32) -> Self {
        Self::at_least_one(people.div_ceil(size.max(1)))
    }

    pub fn at_least_one(groups: u32) -> Self {
        Self(NonZeroU32::new(groups).unwrap_or(NonZeroU32::MIN))
    }

    pub fn get(self) -> u32 {
        self.0.get()
    }

    pub fn vacancies(self, people: u32) -> u32 {
        match people > self.get() {
            true => self.get() / Self::VACANT_SHARE,
            false => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Detail {
    pub people: GroupTarget,
    pub firms: GroupTarget,
    pub orders: GroupTarget,
}

impl Detail {
    const PEOPLE_GROUPS_PER_FIRM_GROUP: u32 = 24;
    const FEWEST_FIRM_GROUPS: u32 = 1_000;
}

impl From<GroupTarget> for Detail {
    fn from(people: GroupTarget) -> Self {
        match people {
            GroupTarget::EACH => Self {
                people,
                firms: GroupTarget::EACH,
                orders: GroupTarget::EACH,
            },
            _ => Self {
                people,
                firms: GroupTarget::at_least_one(
                    (people.get() / Self::PEOPLE_GROUPS_PER_FIRM_GROUP)
                        .max(Self::FEWEST_FIRM_GROUPS),
                ),
                orders: GroupTarget::USUAL_ORDERS,
            },
        }
    }
}

impl FromStr for GroupTarget {
    type Err = ParseIntError;

    fn from_str(text: &str) -> Result<Self, ParseIntError> {
        match text {
            "each" => Ok(Self::EACH),
            _ => text.parse().map(Self),
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Parting {
    Unhired = 0 => UNHIRED_WORD,
    WalkingOut = 1 => WALKING_OUT_WORD,
    Pardoned = 2 => PARDONED_WORD,
    Dismissed = 3 => DISMISSED_WORD,
    Migrating = 4 => MIGRATING_WORD,
    Unhoused = 5 => UNHOUSED_WORD,
    Crowded = 6 => CROWDED_WORD,
    Poorest = 7 => POOREST_WORD,
    Jobless = 8 => JOBLESS_WORD,
    Organized = 9 => ORGANIZED_WORD,
    Founder = 10 => FOUNDER_WORD,
}
}

impl StateCode for Parting {
    const FIELD: Field = Field::PartingReason;
}

pub const CASH_WORDS: usize = 1 + 4 * (HOUSEHOLD_BANDS - 1);
pub const TRIALS: usize = 2;
pub const TRIAL_WORDS: usize = 5;
pub const HOUSEHOLD_BANDS: usize = 8;
pub const BAND_WORDS: usize = 14 + TRIALS * TRIAL_WORDS;
pub const PURSE_WORDS: usize = CASH_WORDS + HOUSEHOLD_BANDS * BAND_WORDS;
pub const CREW_SEATS: usize = 24;
pub const SEAT_WORDS: usize = 8;
pub const CREW_DUTIES: usize = 2;
pub const HOME_SEATS: usize = 8;
pub const HOME_WORDS: usize = 2;
pub const MILL_SEATS: usize = 8;
pub const MILL_WORDS: usize = 2;
pub const CREW_WORDS: usize =
    CREW_SEATS * SEAT_WORDS + CREW_DUTIES + HOME_SEATS * HOME_WORDS + MILL_SEATS * MILL_WORDS;

pub const SHARED_FIELDS: [Field; 15] = [
    Field::Cash,
    Field::LandPlots,
    Field::CropWork,
    Field::DisplacedPlots,
    Field::GrossIncome,
    Field::OpeningGrossIncome,
    Field::IncomeForecast,
    Field::GrainReserve,
    Field::ExpectedGrainSales,
    Field::GrainReviewEarnings,
    Field::GrainReviewMinutes,
    Field::GrainReviewSales,
    Field::RentTreasury,
    Field::RentArrears,
    Field::RentPending,
];

pub const AVERAGED_FIELDS: [Field; 2] = [Field::Fatigue, Field::Grievance];

pub const COMMON_FIELDS: [Field; 18] = [
    Field::Wage,
    Field::Price,
    Field::EquipmentCondition,
    Field::HarvestYear,
    Field::EnterpriseStatus,
    Field::FoodAccess,
    Field::Job,
    Field::JobDaysRemaining,
    Field::PropertyRegion,
    Field::HousingStatus,
    Field::Landlord,
    Field::Miller,
    Field::PriceQuote,
    Field::FoodPrice,
    Field::CohortDelegate,
    Field::GrainQuote,
    Field::BreadShop,
    Field::UnionStanding,
];

attributes! {
    pub enum Kinship {
        Status: Strict,
        Ability: Strict,
        Region: Strict,
        Contract: Strict,
        District: Loose,
        Workplace: Loose,
        Landlord: Loose,
        Wealth: Loose,
        Town: Fine,
        FineWealth: Fine,
        Home: Fine,
        Age: Fine,
        Sex: Fine,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Home {
    pub position: Position,
    pub map_size: u32,
}

impl Home {
    pub const DISTRICTS: u32 = 4;
    pub const STATIONS: u32 = 8;
    const TOWNS: u32 = 32;

    fn tile(self, side: u32) -> u64 {
        let place = |along: u32| u64::from(along) * u64::from(side) / u64::from(self.map_size);
        place(self.position.y) * u64::from(side) + place(self.position.x)
    }

    pub fn district(self) -> u64 {
        self.tile(Self::DISTRICTS)
    }

    pub fn station(self) -> u64 {
        self.tile(Self::STATIONS)
    }

    pub fn town(self) -> u64 {
        self.tile(Self::TOWNS)
    }

    pub fn exact(self) -> u64 {
        self.tile(self.map_size)
    }

    pub(super) fn farm_workplace(self, employer: u64) -> u64 {
        match employer {
            0 => (1u64 << u32::BITS) + self.exact(),
            _ => employer,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Wealth(pub u64);

impl Wealth {
    const FINE_BITS: u32 = 3;

    pub fn doublings(self) -> u64 {
        u64::from(u64::BITS - self.0.leading_zeros())
    }

    pub fn shopping_band(
        self,
        config: &ScenarioConfig,
        bread: u64,
        price: u64,
        shopper: u32,
    ) -> u64 {
        let cycle = u64::from(config.household_need) * u64::from(config.coverage);
        let bill = cycle
            .saturating_mul(2)
            .saturating_sub(bread)
            .saturating_mul(price);
        match bread < cycle && self.0 < bill {
            true => u64::from(shopper),
            false => (1u64 << u32::BITS) + self.fine(),
        }
    }

    pub fn fine(self) -> u64 {
        let leading = (u64::BITS - self.0.leading_zeros()).saturating_sub(Self::FINE_BITS + 1);
        self.0 >> leading
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Economy, Experiment, Scenario, ScenarioConfig};
    use anyhow::Result;

    #[test]
    fn each_part_is_grouped_or_not_on_its_own() -> Result<()> {
        assert_eq!("each".parse::<GroupTarget>()?, GroupTarget::EACH);
        assert_eq!("250".parse::<GroupTarget>()?.get(), 250);
        assert!("none".parse::<GroupTarget>().is_err());
        let written = |target| serde_json::to_string(&target);
        assert_eq!(written(GroupTarget::EACH)?, "\"each\"");
        assert_eq!(written(GroupTarget::at_least_one(250))?, "250");
        assert_eq!(
            serde_json::from_str::<GroupTarget>("\"each\"")?,
            GroupTarget::EACH
        );
        assert_eq!(serde_json::from_str::<GroupTarget>("250")?.get(), 250);
        let nobody = Detail::from(GroupTarget::EACH);
        let firms_only = Detail {
            firms: GroupTarget::at_least_one(100),
            ..nobody
        };
        [(nobody, 200..=200), (firms_only, 90..=110)]
            .into_iter()
            .try_for_each(|(detail, firm_rows)| {
                let scenario = Scenario::for_people(
                    20_000,
                    detail,
                    Economy::Industrial,
                    7,
                    Experiment::Baseline,
                )?;
                assert_eq!(scenario.population_rows(), 20_000);
                assert!(firm_rows.contains(&scenario.firm_rows()));
                assert_eq!(scenario.config().orders(), GroupTarget::EACH);
                Ok(())
            })
    }

    #[test]
    fn wealth_bands_double_and_split_into_eighths() {
        assert_eq!(
            [0, 1, 2, 3, 4].map(|cash| Wealth(cash).doublings()),
            [0, 1, 2, 2, 3]
        );
        assert_eq!(
            [64, 71, 72, 127].map(|cash| Wealth(cash).fine()),
            [8, 8, 9, 15]
        );
    }

    #[test]
    fn everybody_asked_to_live_alone_has_a_row_above_a_million_people() -> Result<()> {
        let people = 1_200_000;
        let alone = Scenario::for_people(
            people,
            Detail::from(GroupTarget::EACH),
            Economy::Industrial,
            7,
            Experiment::Baseline,
        )?;
        assert_eq!(alone.population_rows(), people as usize);
        assert_eq!(alone.purses(alone.actors()), 0);
        Ok(())
    }

    #[test]
    fn every_person_and_every_firm_can_be_a_group_of_one() -> Result<()> {
        let grouped = |people: u32, person: u32| {
            let detail = Detail {
                people: GroupTarget::averaging(people, person),
                firms: GroupTarget::averaging(people, ScenarioConfig::PEOPLE_PER_FIRM),
                orders: GroupTarget::USUAL_ORDERS,
            };
            Scenario::for_people(people, detail, Economy::Industrial, 7, Experiment::Baseline)
        };
        let alone = grouped(10_000, 1)?;
        assert_eq!(alone.population_rows(), 10_000);
        let crowded = grouped(3_000_000, 1_000)?;
        let firms = crowded.actors() - crowded.population_rows();
        assert_eq!(firms, 30_000);
        let rows = crowded.population_rows()..crowded.actors();
        assert!(rows.into_iter().all(|row| crowded.opening_firms(row) == 1));
        Ok(())
    }
}
