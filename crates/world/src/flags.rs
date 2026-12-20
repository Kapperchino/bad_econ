use bad_econ_domain::{Good, Market};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputMarket {
    Grain,
    Flour,
    Construction,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConsumerMarket {
    Fuel,
    Luxury,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MarketFlag {
    Labor,
    Input(InputMarket),
    Consumer(ConsumerMarket),
    Household,
    Payroll,
}
impl From<Market> for MarketFlag {
    fn from(market: Market) -> Self {
        match market {
            Market::Labor => Self::Labor,
            Market::Input(Good::Grain) => Self::Input(InputMarket::Grain),
            Market::Input(Good::Flour) => Self::Input(InputMarket::Flour),
            Market::Input(Good::Construction) => Self::Input(InputMarket::Construction),
            Market::Input(_) => Self::Input(InputMarket::Other),
            Market::Consumer(Good::Coal | Good::Wood) => Self::Consumer(ConsumerMarket::Fuel),
            Market::Consumer(Good::LuxuryClothes | Good::LuxuryFurniture) => {
                Self::Consumer(ConsumerMarket::Luxury)
            }
            Market::Consumer(_) => Self::Consumer(ConsumerMarket::Other),
            Market::Household => Self::Household,
            Market::Payroll => Self::Payroll,
        }
    }
}
