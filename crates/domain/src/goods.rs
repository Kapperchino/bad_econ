use super::codes::{WordCode, word_codes};
use serde::{Deserialize, Deserializer, Serialize};
use std::ops::{Index, IndexMut};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum GoodKind {
    Natural,
    Manufactured,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HomeUse {
    Consumed,
    Stocked,
    Foreign,
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Good {
    Grain = 1,
    Flour = 2,
    Bread = 3,
    Iron = 4,
    Coal = 5,
    Steel = 6,
    Flax = 7,
    Linen = 8,
    Cloth = 9,
    #[serde(alias = "Coats")]
    Clothes = 10,
    Wood = 11,
    Tools = 12,
    Furniture = 13,
    Cotton = 14,
    Dye = 15,
    Glass = 16,
    Construction = 17,
    Housing = 18,
    Locomotives = 19,
    Railway = 20,
    LuxuryClothes = 21,
    LuxuryFurniture = 22,
    Fodder = 23,
}
}

impl Good {
    pub const COUNT: usize = Self::ALL.len();
    pub const CROP_MASK: u32 = (1 << Self::Grain as u32)
        | (1 << Self::Flax as u32)
        | (1 << Self::Cotton as u32)
        | (1 << Self::Dye as u32);
    pub const HARVEST_MASK: u32 = {
        let mut mask = Self::CROP_MASK;
        let mut index = 0;
        while index < Self::ALL.len() {
            let good = Self::ALL[index];
            if let Some(source) = good.by_product_of() {
                mask |= ((Self::CROP_MASK >> source as u32) & 1) << good as u32;
            }
            index += 1;
        }
        mask
    };
    pub const LUXURY_RESERVE_DAYS: u32 = 30;
    pub const CONSUMER_MASK: u32 = {
        let mut mask = 0;
        let mut index = 0;
        while index < Self::ALL.len() {
            let good = Self::ALL[index];
            if good.consumption_interval() > 0 {
                mask |= 1 << good as u32;
            }
            index += 1;
        }
        mask
    };
    pub fn kind(self) -> GoodKind {
        match self {
            Self::Grain
            | Self::Iron
            | Self::Coal
            | Self::Flax
            | Self::Wood
            | Self::Cotton
            | Self::Dye
            | Self::Fodder => GoodKind::Natural,
            Self::Flour
            | Self::Bread
            | Self::Steel
            | Self::Linen
            | Self::Cloth
            | Self::Clothes
            | Self::Tools
            | Self::Furniture
            | Self::Glass
            | Self::Construction
            | Self::Housing
            | Self::Locomotives
            | Self::Railway
            | Self::LuxuryClothes
            | Self::LuxuryFurniture => GoodKind::Manufactured,
        }
    }
    pub const fn inputs(self) -> [Option<Self>; 2] {
        match self {
            Self::Flour => [Some(Self::Grain), None],
            Self::Bread => [Some(Self::Flour), None],
            Self::Steel => [Some(Self::Iron), Some(Self::Coal)],
            Self::Linen => [Some(Self::Flax), None],
            Self::Cloth => [Some(Self::Cotton), Some(Self::Dye)],
            Self::Clothes => [Some(Self::Cloth), Some(Self::Linen)],
            Self::Tools => [Some(Self::Iron), Some(Self::Wood)],
            Self::Furniture | Self::Construction => [Some(Self::Wood), Some(Self::Tools)],
            Self::Glass => [Some(Self::Coal), None],
            Self::Housing => [Some(Self::Construction), None],
            Self::Locomotives => [Some(Self::Steel), Some(Self::Tools)],
            Self::LuxuryClothes => [Some(Self::Clothes), Some(Self::Dye)],
            Self::LuxuryFurniture => [Some(Self::Furniture), Some(Self::Glass)],
            _ => [None, None],
        }
    }
    pub const fn exported_per_mille(self) -> u32 {
        match self {
            Self::Cloth => 600,
            Self::Iron => 350,
            Self::Coal => 80,
            _ => 0,
        }
    }
    pub const fn consumption_interval(self) -> u32 {
        match self {
            Self::Bread => 1,
            Self::Linen | Self::Cloth => 1_040,
            Self::Clothes => 2_080,
            Self::LuxuryClothes => 40,
            Self::Furniture | Self::Glass | Self::LuxuryFurniture => 60,
            _ => 0,
        }
    }
    pub const fn home_use(self) -> HomeUse {
        match self {
            Self::Bread
            | Self::Coal
            | Self::Linen
            | Self::Cloth
            | Self::Clothes
            | Self::Wood
            | Self::Furniture
            | Self::Glass
            | Self::LuxuryClothes
            | Self::LuxuryFurniture => HomeUse::Consumed,
            Self::Grain | Self::Flour | Self::Tools | Self::Fodder => HomeUse::Stocked,
            Self::Iron
            | Self::Steel
            | Self::Flax
            | Self::Cotton
            | Self::Dye
            | Self::Construction
            | Self::Housing
            | Self::Locomotives
            | Self::Railway => HomeUse::Foreign,
        }
    }
    pub fn luxury_basic(self) -> Option<Self> {
        match self {
            Self::LuxuryClothes => Some(Self::Clothes),
            Self::LuxuryFurniture => Some(Self::Furniture),
            _ => None,
        }
    }
    pub const fn storage_decilitres(self) -> u32 {
        match self {
            Self::Grain | Self::Dye => 13,
            Self::Fodder => 20,
            Self::Flour => 17,
            Self::Bread => 16,
            Self::Iron | Self::Steel => 2,
            Self::Coal => 19,
            Self::Flax | Self::Cotton => 25,
            Self::Linen | Self::Cloth => 5,
            Self::Clothes | Self::LuxuryClothes => 40,
            Self::Wood | Self::Tools => 30,
            Self::Glass => 20,
            Self::Furniture => 3_000,
            Self::LuxuryFurniture => 4_000,
            Self::Locomotives => 500_000,
            Self::Construction | Self::Housing | Self::Railway => 0,
        }
    }
    pub fn initial_price(self) -> u32 {
        [
            150, 300, 450, 160, 100, 350, 100, 220, 260, 600, 100, 320, 500, 100, 120, 250, 120,
            10, 800, 1, 1200, 1500, 100,
        ][self.index()]
    }
    pub fn food<T: Default + Copy>(values: [T; 3]) -> PerGood<T> {
        let mut goods = [T::default(); Self::COUNT];
        goods[..3].copy_from_slice(&values);
        PerGood(goods)
    }
    pub const fn index(self) -> usize {
        self as usize - 1
    }
    pub const fn by_product(self) -> Option<Self> {
        match self {
            Self::Grain => Some(Self::Fodder),
            _ => None,
        }
    }
    pub const fn by_product_of(self) -> Option<Self> {
        match self {
            Self::Fodder => Some(Self::Grain),
            _ => None,
        }
    }
    pub fn produced() -> impl Iterator<Item = Self> {
        Self::ALL
            .into_iter()
            .filter(|good| good.by_product_of().is_none())
    }
    pub fn is_crop(self) -> bool {
        Self::CROP_MASK & (1 << self.word()) != 0
    }
}

impl std::fmt::Display for Good {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LuxuryClothes => formatter.write_str("Luxury clothes"),
            Self::LuxuryFurniture => formatter.write_str("Luxury furniture"),
            _ => write!(formatter, "{self:?}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PerGood<T>([T; Good::COUNT]);

impl<T> PerGood<T> {
    pub fn from_fn(mut value: impl FnMut(Good) -> T) -> Self {
        Self(std::array::from_fn(|index| value(Good::ALL[index])))
    }

    pub(crate) fn try_from_fn<E>(value: impl FnMut(Good) -> Result<T, E>) -> Result<Self, E> {
        let values = Good::ALL
            .into_iter()
            .map(value)
            .collect::<Result<Vec<_>, _>>()?;
        let mut values = values.into_iter();
        Ok(Self::from_fn(|_| {
            values.next().expect("one value per good")
        }))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (Good, &T)> + '_ {
        Good::ALL.into_iter().zip(&self.0)
    }

    pub fn values(&self) -> impl ExactSizeIterator<Item = &T> + '_ {
        self.0.iter()
    }

    pub fn map<U>(self, transform: impl FnMut(T) -> U) -> PerGood<U> {
        PerGood(self.0.map(transform))
    }

    pub fn into_array(self) -> [T; Good::COUNT] {
        self.0
    }
}

impl<T: Default + Copy> PerGood<T> {
    pub fn legacy<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error>
    where
        T: Deserialize<'de>,
    {
        let values = Vec::<T>::deserialize(deserializer)?;
        match values.len() {
            3 | 16 | 17 | 18 | 19 | 20 | 22 | Good::COUNT => {
                let mut result = [T::default(); Good::COUNT];
                result[..values.len()].copy_from_slice(&values);
                Ok(Self(result))
            }
            _ => Err(serde::de::Error::custom(
                "expected three legacy goods or the full goods catalogue",
            )),
        }
    }
}

impl<T: Default> Default for PerGood<T> {
    fn default() -> Self {
        Self(std::array::from_fn(|_| T::default()))
    }
}

impl<T> From<[T; Good::COUNT]> for PerGood<T> {
    fn from(values: [T; Good::COUNT]) -> Self {
        Self(values)
    }
}

impl<T> Index<Good> for PerGood<T> {
    type Output = T;

    fn index(&self, good: Good) -> &T {
        &self.0[good.index()]
    }
}

impl<T> IndexMut<Good> for PerGood<T> {
    fn index_mut(&mut self, good: Good) -> &mut T {
        &mut self.0[good.index()]
    }
}
