use crate::*;
use bad_econ_domain::enterprise::{EnterpriseModel, EnterpriseState};
pub use bad_econ_world::columns::by_product;
use bad_econ_world::{
    business::{distributor, merchant, shop},
    columns::{TradeCells, stock_cell},
    sidelines::{kept_back, sells_handmade},
    stock::each_good,
    tables::{Actor, ActorView, Actors, FirmView, Firms},
};

#[derive(CubeType)]
pub struct Trader {
    pub actor: ActorView,
    pub retail: FirmView,
}

#[cube]
impl Trader {
    pub fn new(actor: ActorView, retail: FirmView) -> Trader {
        Trader { actor, retail }
    }

    pub fn at(actors: &Actors, firms: &Firms, row: u32) -> Trader {
        let at = Ref::<Actor>::new(row);
        Trader {
            actor: actors.at(at),
            retail: firms.of(at),
        }
    }

    pub fn row(&self) -> u32 {
        self.actor.id().row()
    }
}

#[derive(CubeType)]
pub struct Marketplace<'a> {
    pub tables: &'a MarketTables,
    pub config: &'a EconomyConfig,
    pub profiles: &'a Profiles<Reading>,
}

#[cube]
impl<'a> Marketplace<'a> {
    pub fn new(
        tables: &'a MarketTables,
        config: &'a EconomyConfig,
        profiles: &'a Profiles<Reading>,
    ) -> Self {
        Marketplace::<'a> {
            tables,
            config,
            profiles,
        }
    }

    pub fn kind(&self, actor: &ActorView) -> Code<ActorKind> {
        self.profiles.at(Ref::beside(actor.id())).kind()
    }
}

#[cube]
pub(crate) fn reserve(market: &Marketplace<'_>, trader: &Trader, good: u32) -> Ticks {
    let config = market.config;
    let actor = &trader.actor;
    let mut held = zero();
    if market.kind(actor).is_household() && good == good_word(Good::Bread) {
        held = ticks(
            actor.food_need().extract(LOW_WORD)
                * (food::HouseholdRation::shopping_days(config) + 1),
            0,
        );
    }
    if good == good_word(Good::Grain) {
        held = actor.grain_reserve();
    }
    if sells_handmade(market.profiles, actor, good) {
        held = kept_back(market.profiles, actor, good);
    }
    if merchant(actor) {
        let available = crate::market::exchange::capacity(config, actor, &trader.retail);
        let stock = actor.inventory(each_good(good));
        let protected = crate::market::distribution::flour_reserve(market, trader, good);
        held = maximum(positive(stock, available), protected);
    }
    held
}

#[cube]
pub(crate) fn supplier(market: &Marketplace<'_>, trader: &Trader, good: u32) -> bool {
    let config = market.config;
    let actor = &trader.actor;
    let k = market.kind(actor);
    let farming = comptime!(config.home_production == HomeProduction::Available)
        && actor.living_members().extract(LOW_WORD) > 0
        && actor.grain_quote().extract(LOW_WORD) > 0;
    let crop = good == good_word(Good::Grain) || good == good_word(Good::Fodder);
    let household_good = good == good_word(Good::Bread) || (farming && crop);
    let dealer = merchant(actor);
    if good == good_word(Good::Construction) {
        k.bits() == good && !dealer
    } else {
        dealer
            || k.bits() == good
            || by_product(k.bits()) == good
            || sells_handmade(market.profiles, actor, good)
            || (k.is_household() && household_good)
    }
}

#[derive(CubeType, Clone, Copy)]
pub(crate) struct Stock {
    pub quote: u32,
    pub available: Ticks,
    pub offered: bool,
}

#[cube]
impl Stock {
    pub fn new(market: &Marketplace<'_>, trader: &Trader, good: u32) -> Self {
        let cells = TradeCells::of(market.profiles, &trader.actor, &trader.retail, good);
        let available = positive(cells.stock.get::<Ticks>(), reserve(market, trader, good));
        Stock {
            quote: cells.price(),
            available,
            offered: supplier(market, trader, good) && !equal(available, zero()),
        }
    }
}

#[cube]
pub(crate) fn offers(market: &Marketplace<'_>, trader: &Trader, good: u32) -> bool {
    supplier(market, trader, good)
        && lt(
            reserve(market, trader, good),
            stock_cell(&trader.actor, good).get::<Ticks>(),
        )
}

#[cube]
pub(crate) fn counterparty(
    market: &Marketplace<'_>,
    timetables: &routing::Timetables,
    buyer: &Trader,
    seller: &Trader,
    good: u32,
    quote: u32,
    trip: u32,
) -> bool {
    let profiles = market.profiles;
    let buyer_is_dealer = distributor(&buyer.actor);
    let seller_is_dealer = distributor(&seller.actor);
    let output = profiles.at(Ref::beside(seller.actor.id())).kind().bits();
    if good == good_word(Good::Construction) {
        output == good && !seller_is_dealer
    } else if buyer_is_dealer && seller_is_dealer {
        crate::market::distribution::profitable_resale(
            market, timetables, buyer, seller, good, quote, trip,
        )
    } else if comptime!(market.config.store_network == StoreNetwork::Separate) {
        let buyer_kind = profiles.at(Ref::beside(buyer.actor.id())).kind();
        let store = shop(&seller.actor);
        let factory = output > 0 && !merchant(&seller.actor);
        let direct = factory && production::outlets::sells_direct(profiles, &seller.actor);
        if buyer_kind.is_household() {
            store
        } else if shop(&buyer.actor) {
            seller_is_dealer
                || direct
                || (factory
                    && profiles
                        .at(Ref::beside(buyer.actor.id()))
                        .typical_capacity()
                        >= comptime!(EnterpriseModel::FACTORY_PURCHASE_CAPACITY))
        } else if buyer_is_dealer {
            !merchant(&seller.actor)
        } else {
            seller_is_dealer || direct
        }
    } else if buyer_is_dealer {
        !seller_is_dealer
    } else if good == good_word(Good::Grain) {
        seller_is_dealer
            || (profiles.at(Ref::beside(buyer.actor.id())).kind().bits() == good_word(Good::Flour)
                && farming::sells_direct(profiles, &seller.actor, output))
    } else {
        output > 0 || comptime!(market.config.home_production == HomeProduction::Unavailable)
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Listing {
    Shops,
    Producers,
    Suppliers,
}

impl Listing {
    fn of(market: MarketFlag, stores: StoreNetwork) -> Self {
        match (market, stores) {
            (MarketFlag::Consumer(_) | MarketFlag::Household, StoreNetwork::Separate) => {
                Self::Shops
            }
            (MarketFlag::Input(InputMarket::Construction), _) => Self::Producers,
            _ => Self::Suppliers,
        }
    }
}

#[cube]
pub fn operating(actor: &ActorView) -> bool {
    actor
        .code::<EnterpriseState>()
        .is(EnterpriseState::Operating)
}

#[cube]
pub(crate) fn trading(actor: &ActorView) -> bool {
    actor
        .code::<EnterpriseState>()
        .before(EnterpriseState::Liquidating)
}

#[cube]
pub(super) fn makes(market: &Marketplace<'_>, trader: &Trader, good: u32) -> bool {
    let kind = market.kind(&trader.actor);
    trading(&trader.actor)
        && !merchant(&trader.actor)
        && (kind.bits() == good || by_product(kind.bits()) == good)
}

#[cube]
pub(super) fn opened(market: &Marketplace<'_>, trader: &Trader) -> bool {
    let actor = &trader.actor;
    market.kind(actor).is_household()
        || actor
            .code::<EnterpriseState>()
            .is_not(EnterpriseState::Forming)
}

#[cube]
pub(super) fn discoverable(
    market: &Marketplace<'_>,
    parameters: &EconomyParameters,
    trader: &Trader,
) -> bool {
    let config = market.config;
    let firm = trader.row();
    let actor = &trader.actor;
    let good = parameters.traded_good();
    let distributor = merchant(actor);
    let k = market.kind(actor);
    let trading = trading(actor);
    let producer = !k.is_household() && k.bits() == good && trading;
    match comptime!(Listing::of(parameters.market, config.store_network)) {
        Listing::Shops => shop(actor) && trading,
        Listing::Producers => producer && !distributor,
        Listing::Suppliers => {
            producer
                || offers(market, trader, good)
                || (distributor
                    && ((firm + parameters.day + good).is_multiple_of(config.retail_rotation)
                        || !equal(trader.retail.retail_demand(each_good(good)), zero()))
                    && trading)
        }
    }
}
