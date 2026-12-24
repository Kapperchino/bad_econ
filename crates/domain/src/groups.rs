use super::{
    Field, Position,
    codes::{StateCode, word_codes},
};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    num::{NonZeroU32, ParseIntError},
    ops::RangeInclusive,
    str::FromStr,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GroupTarget(NonZeroU32);

impl GroupTarget {
    pub const USUAL_SIZE: u32 = 10;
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
}

impl Detail {
    const PEOPLE_GROUPS_PER_FIRM_GROUP: u32 = 24;
    const FEWEST_FIRM_GROUPS: u32 = 1_000;
}

impl From<GroupTarget> for Detail {
    fn from(people: GroupTarget) -> Self {
        Self {
            people,
            firms: GroupTarget::at_least_one(
                (people.get() / Self::PEOPLE_GROUPS_PER_FIRM_GROUP).max(Self::FEWEST_FIRM_GROUPS),
            ),
        }
    }
}

impl FromStr for GroupTarget {
    type Err = ParseIntError;

    fn from_str(text: &str) -> Result<Self, ParseIntError> {
        text.parse().map(Self)
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Parting {
    Unhired = 0 => UNHIRED_WORD,
    Joining = 1 => JOINING_WORD,
    Leaving = 2 => LEAVING_WORD,
    Dismissed = 3 => DISMISSED_WORD,
    Migrating = 4 => MIGRATING_WORD,
    Unhoused = 5 => UNHOUSED_WORD,
}
}

impl StateCode for Parting {
    const FIELD: Field = Field::PartingReason;
}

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

pub const AVERAGED_FIELDS: [Field; 4] = [
    Field::Fatigue,
    Field::Grievance,
    Field::CohortFamineExposure,
    Field::CohortColdExposure,
];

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

crate::enumerated! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Attribute {
        Status,
        District,
        Employer,
        Wealth,
        Town,
        FineWealth,
        Home,
        Age,
        Sex,
    }
}

impl Attribute {
    const COUNT: usize = Self::ALL.len();
    const REQUIRED: usize = Self::Employer as usize + 1;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Traits([u64; Attribute::COUNT]);

impl Traits {
    pub fn of(code: impl Fn(Attribute) -> u64) -> Self {
        Self(Attribute::ALL.map(code))
    }

    fn in_common(&self, other: &Self) -> usize {
        self.0
            .iter()
            .zip(&other.0)
            .take_while(|(own, others)| own == others)
            .count()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Home {
    pub position: Position,
    pub map_size: u32,
}

impl Home {
    const DISTRICTS: u32 = 4;
    const TOWNS: u32 = 32;

    fn tile(self, side: u32) -> u64 {
        let place = |along: u32| u64::from(along) * u64::from(side) / u64::from(self.map_size);
        place(self.position.y) * u64::from(side) + place(self.position.x)
    }

    pub fn district(self) -> u64 {
        self.tile(Self::DISTRICTS)
    }

    pub fn town(self) -> u64 {
        self.tile(Self::TOWNS)
    }

    pub fn exact(self) -> u64 {
        self.tile(self.map_size)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Wealth(pub u64);

impl Wealth {
    const FINE_BITS: u32 = 3;

    pub fn doublings(self) -> u64 {
        u64::from(u64::BITS - self.0.leading_zeros())
    }

    pub fn fine(self) -> u64 {
        let leading = (u64::BITS - self.0.leading_zeros()).saturating_sub(Self::FINE_BITS + 1);
        self.0 >> leading
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Member {
    pub traits: Traits,
    pub order: u32,
    pub people: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Division {
    Alike(usize),
    Evenly(usize),
}

impl Division {
    fn next(members: &[Member], attributes: usize, target: usize) -> Self {
        match attributes {
            Attribute::COUNT => Self::Evenly(smallest_share(members, target)),
            _ => Self::Alike(attributes + 1),
        }
    }

    fn parts(self, group: &[Member]) -> usize {
        match self {
            Self::Alike(attributes) => alike(group, attributes).count(),
            Self::Evenly(share) => group.len().div_ceil(share),
        }
    }

    fn divide(self, group: &[Member]) -> Vec<&[Member]> {
        match self {
            Self::Alike(attributes) => alike(group, attributes).collect(),
            Self::Evenly(share) => group.chunks(share).collect(),
        }
    }
}

fn alike(members: &[Member], attributes: usize) -> impl Iterator<Item = &[Member]> {
    members.chunk_by(move |one, next| one.traits.in_common(&next.traits) >= attributes)
}

fn smallest_share(members: &[Member], target: usize) -> usize {
    let sizes = alike(members, Attribute::COUNT)
        .map(<[Member]>::len)
        .collect::<Vec<_>>();
    let largest = sizes.iter().copied().max().unwrap_or(1);
    first_fitting(1..=largest, &|share| {
        sizes.iter().map(|size| size.div_ceil(share)).sum::<usize>() <= target
    })
}

fn first_fitting(shares: RangeInclusive<usize>, fits: &impl Fn(usize) -> bool) -> usize {
    let (low, high) = shares.into_inner();
    let middle = low + (high - low) / 2;
    match (low == high, fits(middle)) {
        (true, _) => low,
        (false, true) => first_fitting(low..=middle, fits),
        (false, false) => first_fitting(middle + 1..=high, fits),
    }
}

fn finest_fit(members: &[Member], target: usize) -> usize {
    let mut differences = [0usize; Attribute::COUNT + 1];
    members
        .windows(2)
        .for_each(|pair| differences[pair[0].traits.in_common(&pair[1].traits)] += 1);
    (Attribute::REQUIRED..=Attribute::COUNT)
        .rev()
        .find(|&attributes| differences[..attributes].iter().sum::<usize>() < target)
        .unwrap_or(Attribute::REQUIRED)
}

pub(super) fn grouped(members: &mut [Member], target: usize) -> Vec<&[Member]> {
    members.sort_unstable();
    let members = &*members;
    let attributes = finest_fit(members, target);
    let division = Division::next(members, attributes, target);
    let groups = alike(members, attributes).collect::<Vec<_>>();
    let mut largest = groups
        .iter()
        .enumerate()
        .map(|(group, members)| {
            let people = members
                .iter()
                .map(|member| u64::from(member.people))
                .sum::<u64>();
            (Reverse(people), group)
        })
        .collect::<Vec<_>>();
    largest.sort_unstable();
    let mut divided = vec![false; groups.len()];
    largest
        .into_iter()
        .fold(target.saturating_sub(groups.len()), |room, (_, group)| {
            let added = division.parts(groups[group]) - 1;
            divided[group] = added <= room;
            match divided[group] {
                true => room - added,
                false => room,
            }
        });
    groups
        .into_iter()
        .zip(divided)
        .flat_map(|(group, divided)| match divided {
            true => division.divide(group),
            false => vec![group],
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn people() -> Vec<Member> {
        (0..1000u32)
            .map(|order| Member {
                traits: Traits::of(|attribute| match attribute {
                    Attribute::Status => u64::from(order % 3 == 0),
                    Attribute::Employer => u64::from(order % 7),
                    Attribute::Wealth => u64::from(order % 5),
                    Attribute::Home => u64::from(order % 50),
                    _ => 0,
                }),
                order,
                people: 1,
            })
            .collect()
    }

    #[test]
    fn a_larger_target_divides_people_more_finely_and_is_never_exceeded() {
        let counts = [14, 60, 105, 400, 999, 1000, 5000].map(|target| {
            let mut members = people();
            let groups = grouped(&mut members, target);
            assert!(groups.len() <= target);
            assert_eq!(groups.iter().map(|group| group.len()).sum::<usize>(), 1000);
            groups.len()
        });
        assert!(counts.is_sorted());
        assert_eq!(counts[0], 14);
        assert_eq!(counts[5..], [1000, 1000]);
        assert!(counts[3] > 380);
    }

    #[test]
    fn people_with_different_employers_never_share_a_group() {
        let mut members = people();
        grouped(&mut members, 1).into_iter().for_each(|group| {
            assert!(alike(group, Attribute::REQUIRED).count() == 1);
        });
    }

    #[test]
    fn the_order_people_are_listed_in_changes_nothing() {
        let mut listed = people();
        let mut reversed = people().into_iter().rev().collect::<Vec<_>>();
        assert_eq!(grouped(&mut listed, 137), grouped(&mut reversed, 137));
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
}
