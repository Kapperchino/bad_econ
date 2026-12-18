use super::Good;

enumerated! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Occupation {
        Mining,
        Textiles,
        Clothing,
        Building,
        Metals,
        Furnishing,
        Transport,
    }
}

impl Occupation {
    pub const FARMERS_PER_MILLE: u32 = 33;
    const FOOD_TRADES_PER_MILLE: u32 = 23;
    const DEALING_PER_MILLE: u32 = 48;

    pub const fn supplied_by(good: Good) -> Option<Self> {
        match good {
            Good::Coal | Good::Iron => Some(Self::Mining),
            Good::Cloth | Good::Linen | Good::Cotton | Good::Flax | Good::Dye => {
                Some(Self::Textiles)
            }
            Good::Clothes | Good::LuxuryClothes => Some(Self::Clothing),
            Good::Construction => Some(Self::Building),
            Good::Steel | Good::Tools | Good::Locomotives => Some(Self::Metals),
            Good::Wood | Good::Furniture | Good::LuxuryFurniture | Good::Glass => {
                Some(Self::Furnishing)
            }
            Good::Railway => Some(Self::Transport),
            Good::Grain | Good::Flour | Good::Bread | Good::Housing | Good::Fodder => None,
        }
    }

    pub const fn per_mille(self) -> u32 {
        match self {
            Self::Mining => 36,
            Self::Textiles => 125,
            Self::Clothing => 91,
            Self::Building => 51,
            Self::Metals => 43,
            Self::Furnishing => 16,
            Self::Transport => 45,
        }
    }

    fn trades_per_mille() -> u32 {
        Self::FOOD_TRADES_PER_MILLE
            + Self::DEALING_PER_MILLE
            + Self::ALL.into_iter().map(Self::per_mille).sum::<u32>()
    }

    pub fn tradespeople(workers: u64, farmhands: u64) -> u64 {
        (workers * u64::from(1000 - Self::FARMERS_PER_MILLE) / 1000).saturating_sub(farmhands)
    }

    pub fn workers(self, tradespeople: u64) -> u64 {
        tradespeople * u64::from(self.per_mille()) / u64::from(Self::trades_per_mille())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workers_outside_farming_follow_the_census_shares_of_the_trades() {
        assert_eq!(Occupation::tradespeople(1_000_000, 167_000), 800_000);
        assert_eq!(Occupation::tradespeople(1_000_000, 1_000_000), 0);
        assert_eq!(Occupation::trades_per_mille(), 478);
        assert_eq!(Occupation::Textiles.workers(478_000), 125_000);
        assert_eq!(Occupation::Mining.workers(478_000), 36_000);
        let placed = Occupation::ALL
            .into_iter()
            .map(|occupation| occupation.workers(478_000))
            .sum::<u64>();
        assert_eq!(placed, 407_000);
    }

    #[test]
    fn every_trade_good_supplies_one_occupation_and_food_supplies_none() {
        assert_eq!(
            Occupation::supplied_by(Good::Cotton),
            Some(Occupation::Textiles)
        );
        assert_eq!(
            Occupation::supplied_by(Good::Railway),
            Some(Occupation::Transport)
        );
        assert_eq!(Occupation::supplied_by(Good::Bread), None);
    }
}
