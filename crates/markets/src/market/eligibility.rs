use crate::*;
use bad_econ_domain::enterprise::{EnterpriseModel, EnterpriseState};
pub use bad_econ_world::columns::by_product;
use bad_econ_world::{
    business::{distributor, merchant, shop},
    columns::{TradeCells, stock_on_hand},
    sidelines::{kept_back, sells_handmade},
    stock::each_good,
    tables::{Actor, ActorView, Actors, FirmView, Firms},
};

#[value]
pub struct Trader {
    pub actor: ActorView,
    pub retail: FirmView,
}

#[calculation]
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

#[value]
pub struct Marketplace<'a> {
    pub tables: &'a MarketTables,
    pub config: &'a EconomyConfig,
    pub profiles: &'a Profiles<Reading>,
}

#[calculation]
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

#[calculation]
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

#[calculation]
pub(crate) fn supplier(market: &Marketplace<'_>, trader: &Trader, good: u32) -> bool {
    let config = market.config;
    let actor = &trader.actor;
    let k = market.kind(actor);
    let farming = (const { config.home_production == HomeProduction::Available })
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

#[value]
#[derive(Clone, Copy)]
pub(crate) struct Stock {
    pub quote: u32,
    pub available: Ticks,
    pub offered: bool,
}

#[calculation]
impl Stock {
    pub fn new(market: &Marketplace<'_>, trader: &Trader, good: u32) -> Self {
        let cells = TradeCells::of(market.profiles, &trader.actor, &trader.retail, good);
        let available = positive(cells.available(), reserve(market, trader, good));
        Stock {
            quote: cells.price(),
            available,
            offered: supplier(market, trader, good) && !equal(available, zero()),
        }
    }
}

#[calculation]
pub(crate) fn offers(market: &Marketplace<'_>, trader: &Trader, good: u32) -> bool {
    supplier(market, trader, good)
        && lt(
            reserve(market, trader, good),
            stock_on_hand(&trader.actor, good),
        )
}

#[calculation]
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
    } else if const { market.config.store_network == StoreNetwork::Separate } {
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
                        >= const { EnterpriseModel::FACTORY_PURCHASE_CAPACITY })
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
        output > 0 || const { market.config.home_production == HomeProduction::Unavailable }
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

#[calculation]
pub fn operating(actor: &ActorView) -> bool {
    actor
        .code::<EnterpriseState>()
        .is(EnterpriseState::Operating)
}

#[calculation]
pub(crate) fn trading(actor: &ActorView) -> bool {
    actor
        .code::<EnterpriseState>()
        .before(EnterpriseState::Liquidating)
}

#[calculation]
pub(super) fn makes(market: &Marketplace<'_>, trader: &Trader, good: u32) -> bool {
    let kind = market.kind(&trader.actor);
    trading(&trader.actor)
        && !merchant(&trader.actor)
        && (kind.bits() == good || by_product(kind.bits()) == good)
}

#[calculation]
pub(super) fn opened(market: &Marketplace<'_>, trader: &Trader) -> bool {
    let actor = &trader.actor;
    market.kind(actor).is_household()
        || actor
            .code::<EnterpriseState>()
            .is_not(EnterpriseState::Forming)
}

#[calculation]
pub(super) fn discoverable(
    market: &Marketplace<'_>,
    parameters: &EconomyParameters,
    trader: &Trader,
) -> bool {
    let config = market.config;
    let actor = &trader.actor;
    let good = parameters.traded_good();
    let distributor = merchant(actor);
    let profile = market.profiles.at(Ref::beside(actor.id()));
    let k = profile.kind();
    let trading = trading(actor);
    let producer = !k.is_household() && k.bits() == good && trading;
    match const { Listing::of(parameters.market, config.store_network) } {
        Listing::Shops => shop(actor) && trading,
        Listing::Producers => producer && !distributor,
        Listing::Suppliers => {
            let turn = profile.sequence() + parameters.day + good;
            producer
                || offers(market, trader, good)
                || (distributor
                    && (turn.is_multiple_of(config.retail_rotation)
                        || !equal(trader.retail.retail_demand(each_good(good)), zero()))
                    && trading)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_core::testing::device;
    use bad_econ_core::{model, system::Config, world::Version};
    use bad_econ_domain::{
        Economy, Experiment, GroupTarget, LayoutColumn, RetailAccount, Scenario,
    };
    use bad_econ_world::{
        configuration::Configured,
        tables::ActorRow,
        world::{Opening, World},
    };

    #[model]
    fn list_suppliers(
        actor: &mut Actor,
        config: EconomyConfig,
        tables: MarketTables,
        profiles: Profiles<Reading>,
        firms: Firms,
        terms: Config<EconomyParameters>,
    ) {
        if actor.id().row() >= config.first_firm {
            let market = Marketplace::new(&tables, &config, &profiles);
            let trader = Trader::new(actor.view(), firms.beside(&actor).view());
            let listed = discoverable(&market, &terms.value, &trader);
            actor.demand = ticks(listed as u32, 0);
        }
    }

    #[test]
    fn idle_suppliers_keep_their_turn_after_household_compression_on_gpu() -> Result<()> {
        let device = device(64)?;
        let scenario = Scenario::for_people(
            2_000,
            GroupTarget::at_least_one(50),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        let demand = scenario.layout().column(LayoutColumn::Retail {
            account: RetailAccount::Demand,
            good: Good::Steel,
        });
        let first = state.actors.first_firm();
        for row in first..first + 3 {
            state.set_code(row, EnterpriseModel::Distributor);
            state.set_code(row, EnterpriseState::Operating);
            state.set(Field::inventory(Good::Steel), row, 0);
            state.set(demand, row, u64::from(row == first + 2));
        }
        let mut config = Configured::new(&device, &scenario, &state);
        config.config.retail_rotation = 7;
        let seller = state.actors.at(first).identity.0 as u32 - 1;
        let good = Good::Steel as u32;
        let day = 7 - (seller + good) % 7;
        assert_ne!((first as u32 + day + good) % 7, 0);
        let world = World::new(
            &device,
            Opening {
                config,
                capacity: state.actors.len(),
                balances: Vec::new(),
                scenario,
                state: state.clone(),
            },
        )?;
        world
            .play()
            .tune(EconomyParameters {
                good,
                day,
                ..EconomyParameters::new(MarketFlag::Input(InputMarket::Other))
            })
            .run(list_suppliers);
        world.check()?;
        state.values = world.ledger(Version::Live)?;
        assert_eq!(
            [0, 1, 2].map(|i| state.get(Field::Demand, first + i)),
            [1, 0, 1]
        );
        Ok(())
    }
}
