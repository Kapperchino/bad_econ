use crate::*;
use bad_econ_domain::{
    RetailAccount,
    enterprise::{EnterpriseModel, EnterpriseState},
};
pub use bad_econ_world::columns::{TradeFields, by_product, trade_stock_field};

#[cube]
pub(crate) fn reserve(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    actor: u32,
    good: u32,
) -> Ticks {
    let config = economy.ledger.config;
    let mut held = zero();
    if economy.profiles.at(Ref::new(actor)).kind().is_household() && good == good_word(Good::Bread)
    {
        held = ticks(
            economy.ledger.number(Field::FoodNeed, actor)
                * (food::HouseholdRation::shopping_days(config) + 1),
            0,
        );
    }
    if good == good_word(Good::Grain) {
        held = economy.ledger.value(Field::GrainReserve, actor);
    }
    if pricing::merchant(&economy.ledger, actor) {
        let available = market::exchange::capacity(&economy.ledger, actor);
        let stock = economy
            .ledger
            .good_value(GoodAccount::Inventory, good, actor);
        let protected = market::distribution::flour_reserve(tables, economy, actor, good);
        held = maximum(positive(stock, available), protected);
    }
    held
}

#[cube]
pub(crate) fn supplier(economy: &EconomyView<'_>, actor: u32, good: u32) -> bool {
    let config = economy.ledger.config;
    let k = economy.profiles.at(Ref::new(actor)).kind();
    let farming = comptime!(config.home_production == HomeProduction::Available)
        && economy.ledger.number(Field::LivingMembers, actor) > 0;
    let fodder_quote = economy.ledger.number_at(
        LedgerField::retail(config, good, comptime!(RetailAccount::Quote)),
        actor,
    );
    let household_good = good == good_word(Good::Bread)
        || (farming
            && good == good_word(Good::Grain)
            && economy.ledger.number(Field::GrainQuote, actor) > 0)
        || (farming && good == good_word(Good::Fodder) && fodder_quote > 0);
    let dealer = pricing::merchant(&economy.ledger, actor);
    if good == good_word(Good::Construction) {
        k.bits() == good && !dealer
    } else {
        dealer
            || k.bits() == good
            || by_product(k.bits()) == good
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
    pub fn new(tables: &MarketTables, economy: &EconomyView<'_>, actor: u32, good: u32) -> Self {
        let terms = TradeFields::new(economy.profiles, economy.ledger.config, actor, good);
        let available = positive(
            economy.ledger.value_at(terms.stock, actor),
            reserve(tables, economy, actor, good),
        );
        Stock {
            quote: economy.ledger.number_at(terms.price, actor),
            available,
            offered: supplier(economy, actor, good) && !equal(available, zero()),
        }
    }
}

#[cube]
pub(crate) fn offers(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    actor: u32,
    good: u32,
) -> bool {
    supplier(economy, actor, good)
        && lt(
            reserve(tables, economy, actor, good),
            economy
                .ledger
                .value_at(trade_stock_field(economy.ledger.config, good), actor),
        )
}

#[cube]
pub(crate) fn counterparty(
    economy: &EconomyView<'_>,
    timetables: &routing::Timetables,
    buyer: u32,
    seller: u32,
    good: u32,
    quote: u32,
    trip: u32,
) -> bool {
    let buyer_is_dealer = pricing::distributor(&economy.ledger, buyer);
    let seller_is_dealer = pricing::distributor(&economy.ledger, seller);
    let output = economy.profiles.at(Ref::new(seller)).kind().bits();
    if good == good_word(Good::Construction) {
        output == good && !seller_is_dealer
    } else if buyer_is_dealer && seller_is_dealer {
        market::distribution::profitable_resale(
            economy, timetables, buyer, seller, good, quote, trip,
        )
    } else if comptime!(economy.ledger.config.store_network == StoreNetwork::Separate) {
        let buyer_kind = economy.profiles.at(Ref::new(buyer)).kind();
        let store = pricing::shop(&economy.ledger, seller);
        let factory = output > 0 && !pricing::merchant(&economy.ledger, seller);
        let direct =
            factory && production::outlets::sells_direct(&economy.ledger, economy.profiles, seller);
        if buyer_kind.is_household() {
            store
        } else if pricing::shop(&economy.ledger, buyer) {
            seller_is_dealer
                || direct
                || (factory
                    && economy.profiles.at(Ref::new(buyer)).capacity()
                        >= comptime!(EnterpriseModel::FACTORY_PURCHASE_CAPACITY))
        } else if buyer_is_dealer {
            !pricing::merchant(&economy.ledger, seller)
        } else {
            seller_is_dealer || direct
        }
    } else if buyer_is_dealer {
        !seller_is_dealer
    } else if good == good_word(Good::Grain) {
        seller_is_dealer
            || (economy.profiles.at(Ref::new(buyer)).kind().bits() == good_word(Good::Flour)
                && farming::FarmSite::new(seller, output).sells_direct(&economy.ledger))
    } else {
        output > 0
            || comptime!(economy.ledger.config.home_production == HomeProduction::Unavailable)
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
pub(super) fn discoverable(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    firm: u32,
) -> bool {
    let good = parameters.traded_good();
    let distributor = pricing::merchant(&economy.ledger, firm);
    let k = economy.profiles.at(Ref::new(firm)).kind();
    let trading = economy
        .ledger
        .code::<EnterpriseState>(firm)
        .before(EnterpriseState::Liquidating);
    let producer = !k.is_household() && k.bits() == good && trading;
    match comptime!(Listing::of(
        parameters.market,
        economy.ledger.config.store_network
    )) {
        Listing::Shops => pricing::shop(&economy.ledger, firm) && trading,
        Listing::Producers => producer && !distributor,
        Listing::Suppliers => {
            producer
                || offers(tables, economy, firm, good)
                || (distributor
                    && ((firm + parameters.day + good)
                        .is_multiple_of(economy.ledger.config.retail_rotation)
                        || !equal(
                            economy.ledger.value_at(
                                LedgerField::retail(
                                    economy.ledger.config,
                                    good,
                                    comptime!(RetailAccount::Demand),
                                ),
                                firm,
                            ),
                            zero(),
                        ))
                    && trading)
        }
    }
}
