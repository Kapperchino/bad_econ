use super::preparation::BrokerSearch;
use super::{CheckoutPool, LargeTier, MarketRound, MarketScale, MarketsRef};
use crate::{
    configuration::HomeProduction,
    market::search::{
        FirmList, IndexStep, MemberOrder, OrderCollection, StapleShops, SupplyRecords,
        SupplySource,
        quotes::{QUOTE_MASK_WORDS, QuoteSource},
    },
};
use bad_econ_compute::capabilities::{Backend, Platform};
use bad_econ_compute::parallel::ScanMode;
use bad_econ_domain::{Economy, Good, Market, StoreNetwork};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GrainSearch {
    Standard,
    FirmIndex,
}

impl GrainSearch {
    fn new(round: &MarketRound, markets: MarketsRef<'_>) -> Self {
        let config = &markets.world.economy.config;
        match (
            round.market,
            config.home_production,
            config.spatial_side,
            round.scale,
            round.parameters.scan,
            markets.world.device.capabilities.planes.min,
            config.economy,
        ) {
            (
                Market::Input(Good::Grain),
                HomeProduction::Available,
                1,
                MarketScale::Large(_),
                ScanMode::Plane,
                32,
                Economy::Agrarian,
            ) => Self::FirmIndex,
            _ => Self::Standard,
        }
    }

    fn steps(self, refresh: Refresh) -> &'static [IndexStep] {
        match (self, refresh) {
            (Self::FirmIndex, Refresh::Build) => {
                &[IndexStep::Records(SupplyRecords::Grain(FirmList::Collect))]
            }
            (Self::FirmIndex, Refresh::Update) => {
                &[IndexStep::Records(SupplyRecords::Grain(FirmList::Retain))]
            }
            (Self::Standard, _) => &[],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PriceRanking {
    Indexed,
    Scanned,
}

impl PriceRanking {
    fn new(round: &MarketRound, markets: MarketsRef<'_>) -> Self {
        match (
            round.checkout,
            markets.world.economy.config.spatial_side,
            markets.world.device.capabilities.backend,
        ) {
            (CheckoutPool::Pooled, 1, Backend::Metal) => Self::Indexed,
            _ => Self::Scanned,
        }
    }
}

#[derive(Clone, Copy)]
enum ShopPrices {
    Listed,
    Unlisted,
}

impl ShopPrices {
    fn of(market: Market) -> Self {
        match market {
            Market::Household => Self::Listed,
            _ => Self::Unlisted,
        }
    }

    fn steps(self, refresh: Refresh) -> &'static [IndexStep] {
        match (self, refresh) {
            (Self::Listed, Refresh::Build) => {
                &[IndexStep::Order(MemberOrder::Price), IndexStep::PriceLists]
            }
            (Self::Listed, Refresh::Update) => &[IndexStep::PriceLists],
            (Self::Unlisted, _) => &[],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum InputOffers {
    Unlisted,
    Listed,
    Exchange,
}

impl InputOffers {
    fn new(round: &MarketRound, markets: MarketsRef<'_>) -> Self {
        match (
            round.market,
            round.scale,
            markets.world.device.capabilities.backend,
            BrokerSearch::new(markets, round),
        ) {
            (Market::Input(Good::Bread | Good::Grain | Good::Flour), _, _, _) => Self::Unlisted,
            (Market::Input(_), MarketScale::Large(_), Backend::Metal, BrokerSearch::Disabled) => {
                Self::Listed
            }
            (Market::Input(_), MarketScale::Large(_), Backend::Metal, _) => Self::Exchange,
            _ => Self::Unlisted,
        }
    }

    pub(super) fn program_source(self) -> SupplySource {
        match self {
            Self::Exchange => SupplySource::Exchange,
            Self::Unlisted | Self::Listed => SupplySource::Listed,
        }
    }

    fn steps(self) -> &'static [IndexStep] {
        match self {
            Self::Listed => &[IndexStep::Records(SupplyRecords::Listed)],
            Self::Unlisted | Self::Exchange => &[],
        }
    }
}

#[derive(Clone, Copy)]
enum Summaries {
    Absent,
    Indexed,
    MinimumQuotes,
}

impl Summaries {
    fn of(market: Market) -> Self {
        match market {
            Market::Input(Good::Bread) | Market::Household => Self::MinimumQuotes,
            Market::Consumer(_) => Self::Indexed,
            _ => Self::Absent,
        }
    }

    fn steps(self) -> &'static [IndexStep] {
        match self {
            Self::Absent => &[],
            Self::Indexed => &[IndexStep::Records(SupplyRecords::Indexed)],
            Self::MinimumQuotes => &[
                IndexStep::Records(SupplyRecords::Indexed),
                IndexStep::MinimumQuotes,
            ],
        }
    }
}

#[derive(Clone, Copy)]
enum Locations {
    Unsorted,
    Sorted,
}

impl Locations {
    fn of(market: Market) -> Self {
        match market {
            Market::Consumer(_) => Self::Sorted,
            _ => Self::Unsorted,
        }
    }

    fn steps(self) -> &'static [IndexStep] {
        match self {
            Self::Sorted => &[
                IndexStep::Order(MemberOrder::Location),
                IndexStep::EmptyBounds,
            ],
            Self::Unsorted => &[],
        }
    }
}

#[derive(Clone, Copy)]
enum RoadTiles {
    Absent,
    Built,
}

impl RoadTiles {
    fn new(round: &MarketRound, markets: MarketsRef<'_>, collection: OrderCollection) -> Self {
        match (
            collection,
            round.scale,
            markets.world.economy.config.spatial_side,
        ) {
            (OrderCollection::ConsumerMask, MarketScale::Large(LargeTier::Regional), 1) => {
                Self::Built
            }
            _ => Self::Absent,
        }
    }

    fn steps(self) -> &'static [IndexStep] {
        match self {
            Self::Built => &[IndexStep::RoadTiles],
            Self::Absent => &[],
        }
    }
}

#[derive(Clone, Copy)]
enum Refresh {
    Build,
    Update,
}

impl Refresh {
    fn of(round: &MarketRound, stores: StoreNetwork) -> Self {
        match (round.round.index(), round.market, stores) {
            (0, _, _) | (_, Market::Household, StoreNetwork::Combined) => Self::Build,
            _ => Self::Update,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct SellerIndex {
    summaries: Summaries,
    pub(super) quotes: QuoteSource,
    pub(super) input_offers: InputOffers,
    pub(super) prices: PriceRanking,
    shop_prices: ShopPrices,
    pub(super) staple: StapleShops,
    pub(super) grain: GrainSearch,
    locations: Locations,
    roads: RoadTiles,
    refresh: Refresh,
}

impl SellerIndex {
    pub(super) fn new(
        round: &MarketRound,
        markets: MarketsRef<'_>,
        members: usize,
        collection: OrderCollection,
    ) -> Self {
        Self {
            summaries: Summaries::of(round.market),
            quotes: Self::quote_source(round, markets, members),
            input_offers: InputOffers::new(round, markets),
            prices: PriceRanking::new(round, markets),
            shop_prices: ShopPrices::of(round.market),
            staple: Self::staple_shops(round, markets),
            grain: GrainSearch::new(round, markets),
            locations: Locations::of(round.market),
            roads: RoadTiles::new(round, markets, collection),
            refresh: Refresh::of(round, markets.world.economy.config.store_network),
        }
    }

    pub(super) fn supply_steps(&self) -> Vec<IndexStep> {
        [
            self.summaries.steps(),
            Self::quote_steps(self.quotes),
            self.input_offers.steps(),
            self.shop_prices.steps(self.refresh),
            Self::staple_steps(self.staple, self.refresh),
            self.grain.steps(self.refresh),
            self.locations.steps(),
        ]
        .concat()
    }

    pub(super) fn prepared_steps(&self) -> &'static [IndexStep] {
        self.roads.steps()
    }

    fn quote_steps(quotes: QuoteSource) -> &'static [IndexStep] {
        match quotes {
            QuoteSource::Masked => &[IndexStep::QuoteMasks],
            QuoteSource::FromLedger | QuoteSource::Indexed => &[],
        }
    }

    fn staple_steps(staple: StapleShops, refresh: Refresh) -> &'static [IndexStep] {
        match (staple, refresh) {
            (StapleShops::Indexed, Refresh::Build) => &[
                IndexStep::LocalShops,
                IndexStep::Records(SupplyRecords::Staple),
            ],
            (StapleShops::Indexed, Refresh::Update) => &[IndexStep::Records(SupplyRecords::Staple)],
            (StapleShops::Scanned, _) => &[],
        }
    }

    fn staple_shops(round: &MarketRound, markets: MarketsRef<'_>) -> StapleShops {
        let config = &markets.world.economy.config;
        let capabilities = markets.world.device.capabilities;
        match (
            (round.market, config.economy),
            capabilities.platform,
            (config.home_production, config.store_network),
            round.scale,
            config.spatial_side,
        ) {
            (
                (Market::Input(Good::Flour), _) | (Market::Input(Good::Grain), Economy::Industrial),
                Platform::MetalSimdgroups,
                (HomeProduction::Available, StoreNetwork::Separate),
                MarketScale::Large(_),
                1,
            ) => StapleShops::Indexed,
            _ => StapleShops::Scanned,
        }
    }

    fn quote_source(round: &MarketRound, markets: MarketsRef<'_>, members: usize) -> QuoteSource {
        let capacity = round.count / members.max(1);
        match (
            round.market,
            round.scale,
            markets.world.economy.config.spatial_side,
            capacity,
        ) {
            (
                Market::Consumer(
                    Good::Wood | Good::Coal | Good::LuxuryClothes | Good::LuxuryFurniture,
                ),
                MarketScale::Large(_),
                side,
                words,
            ) => match (side, words) {
                (1, words) if words >= 3 + QUOTE_MASK_WORDS as usize => QuoteSource::Masked,
                (_, 3..) => QuoteSource::Indexed,
                _ => QuoteSource::FromLedger,
            },
            _ => QuoteSource::FromLedger,
        }
    }
}
