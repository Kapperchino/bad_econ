use crate::domain::{RetailAccount, enterprise::EnterpriseModel};
use crate::simulation::economy::*;

#[cube]
pub(in crate::simulation::economy) fn reserve(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    actor: u32,
    good: u32,
) -> Ticks {
    let config = economy.ledger.config;
    let mut held = zero();
    if economy.actors.kind(actor).is_household() && good == good_word(Good::Bread) {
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
        let available = market::search::exchange::capacity(&economy.ledger, actor);
        let stock = economy.ledger.value_at(good, actor);
        let protected = market::distribution::flour_reserve(tables, economy, actor, good);
        held = maximum(positive(stock, available), protected);
    }
    held
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct TradeFields {
    pub stock: u32,
    pub price: u32,
    pub sales: u32,
}

#[cube]
impl TradeFields {
    pub fn new(actors: &ActorTable, config: &EconomyConfig, seller: u32, good: u32) -> Self {
        let grain = good == good_word(Good::Grain) && actors.kind(seller).is_household();
        TradeFields {
            stock: trade_stock_field(good),
            price: select(
                grain,
                field_word(Field::GrainQuote),
                select(
                    good > 0
                        && !actors.kind(seller).is_household()
                        && actors.kind(seller).bits() != good,
                    pricing::retail_field(config, good, comptime!(RetailAccount::Quote)),
                    field_word(Field::Price),
                ),
            ),
            sales: select(
                grain,
                field_word(Field::GrainSales),
                field_word(Field::Sales),
            ),
        }
    }
}

#[cube]
pub(in crate::simulation::economy) fn trade_stock_field(good: u32) -> u32 {
    select(
        good == good_word(Good::Construction),
        field_word(Field::Pipeline),
        good,
    )
}

#[cube]
pub(in crate::simulation::economy) fn supplier(
    economy: &EconomyView<'_>,
    actor: u32,
    good: u32,
) -> bool {
    let config = economy.ledger.config;
    let k = economy.actors.kind(actor);
    let household_good = good == good_word(Good::Bread)
        || (comptime!(config.home_mode == Feature::Enabled)
            && good == good_word(Good::Grain)
            && economy.ledger.number(Field::LivingMembers, actor) > 0
            && economy.ledger.number(Field::GrainQuote, actor) > 0);
    let dealer = pricing::merchant(&economy.ledger, actor);
    if good == good_word(Good::Construction) {
        k.bits() == good && !dealer
    } else {
        dealer || k.bits() == good || (k.is_household() && household_good)
    }
}

#[cube]
pub(in crate::simulation::economy) fn offers(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    actor: u32,
    good: u32,
) -> bool {
    supplier(economy, actor, good)
        && lt(
            reserve(tables, economy, actor, good),
            economy.ledger.value_at(trade_stock_field(good), actor),
        )
}

#[cube]
pub(in crate::simulation::economy) fn counterparty(
    economy: &EconomyView<'_>,
    buyer: u32,
    seller: u32,
    good: u32,
    quote: u32,
    trip: u32,
) -> bool {
    let buyer_is_dealer = pricing::distributor(&economy.ledger, buyer);
    let seller_is_dealer = pricing::distributor(&economy.ledger, seller);
    let output = economy.actors.kind(seller).bits();
    if good == good_word(Good::Construction) {
        output == good && !seller_is_dealer
    } else if buyer_is_dealer && seller_is_dealer {
        market::distribution::profitable_resale(economy, buyer, seller, good, quote, trip)
    } else if comptime!(economy.ledger.config.separate_stores == Feature::Enabled) {
        let buyer_kind = economy.actors.kind(buyer);
        let store = pricing::shop(&economy.ledger, seller);
        let factory = output > 0 && !pricing::merchant(&economy.ledger, seller);
        if buyer_kind.is_household() {
            store
        } else if pricing::shop(&economy.ledger, buyer) {
            seller_is_dealer
                || (factory
                    && economy.actors.capacity(buyer)
                        >= comptime!(EnterpriseModel::FACTORY_PURCHASE_CAPACITY))
        } else if buyer_is_dealer {
            !pricing::merchant(&economy.ledger, seller)
        } else if good == good_word(Good::Grain) {
            seller_is_dealer
                || (buyer_kind.bits() == good_word(Good::Flour)
                    && farming::FarmSite::new(seller, output).sells_direct(&economy.ledger))
        } else {
            factory || seller_is_dealer
        }
    } else if buyer_is_dealer {
        !seller_is_dealer
    } else if good == good_word(Good::Grain) {
        seller_is_dealer
            || (economy.actors.kind(buyer).bits() == good_word(Good::Flour)
                && farming::FarmSite::new(seller, output).sells_direct(&economy.ledger))
    } else {
        output > 0 || comptime!(economy.ledger.config.home_mode == Feature::Disabled)
    }
}

#[cube]
pub(in crate::simulation::economy) fn household_purchase(
    actors: &ActorTable,
    buyer: u32,
    #[comptime] market: MarketFlag,
) -> bool {
    match comptime!(market) {
        MarketFlag::Consumer(_) | MarketFlag::Household => true,
        MarketFlag::Input(_) => actors.kind(buyer).is_household(),
        _ => false,
    }
}
