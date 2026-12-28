use super::{
    assignment::{Assignment, BuyerTerms, Buyers, Shelves},
    crew::Crew,
    distribution,
    eligibility::{Stock, opened},
    feedback::{StapleRequests, turn_away},
    posting::{Deals, orders_in},
    purses::{Basket, Baskets, Budgets, Errand, Shoppers, cell_of},
    stall::{Booth, Seller, Stall, whole},
};
use crate::market::eligibility::{Marketplace, Trader};
use crate::*;
use bad_econ_compute::{Device, gpu::random::mix};
use bad_econ_core::{
    list::{List, Listed, Listing, Packed},
    operator::{TradeRows, Unmet},
    parameters,
    play::Play,
    record,
    stream::StreamStore,
    system,
    system::{Config, RowId},
    table,
    table::{At, Ref, Unique},
    tally::{Pooled, Post, Sums, Tally},
    world::TableStore,
};
use bad_econ_domain::{codes::word_codes, enterprise::FoodAccess};
use bad_econ_world::{
    host::Control,
    sidelines::{sells_handmade, sells_on_the_side},
    tables::{Actor, Actors, Firms, LocalMarket, LocalMarkets, Refusals, Settlement},
    towns::HomeTowns,
};

const COMPARED_SHOPS: u32 = 8;
const SHELF_WINDOW: u32 = 128;
const UNOBSERVED: u32 = u32::MAX;

#[record]
pub struct Display {
    seller: u32,
    kind: u32,
    opened: u32,
    quote: u32,
    available: Ticks,
}

#[record]
pub struct Trip {
    shopper: u32,
    access: u32,
}

struct Displays;
struct Trips;
struct Lacking;

impl List for Displays {
    type Row = Display;
}

impl List for Trips {
    type Row = Trip;
}

impl List for Lacking {
    type Row = Unmet;
}

#[table]
pub struct Shortage {
    good: u32,
    first_seller: u32,
    missed: u32,
    turned_away: u32,
}

struct Missed;
struct TurnedAway;
struct Unserved;

impl Tally for Missed {
    type By = Seller;
}

impl Tally for TurnedAway {
    type By = Seller;
}

impl Tally for Unserved {
    type By = Settlement;
}

fn compared_shops(side: Buyers, market: MarketFlag) -> u32 {
    match (side, market) {
        (Buyers::Firms, _) | (_, MarketFlag::Household) => SHELF_WINDOW,
        _ => COMPARED_SHOPS,
    }
}

fn staples(side: Buyers, stores: StoreNetwork, market: MarketFlag) -> StapleRequests {
    match side {
        Buyers::Shoppers => StapleRequests::of(stores, market),
        Buyers::Firms => StapleRequests::Unobserved,
    }
}

pub struct Shortfall<'a> {
    pub booth: &'a Booth<'a>,
    pub assignment: &'a Assignment,
    pub deals: StreamStore,
}

impl<'a> Shortfall<'a> {
    pub fn report(shortfalls: &'a [Self]) {
        let days = shortfalls.iter().map(Self::day).collect::<Vec<_>>();
        let reports = || shortfalls.iter().zip(&days);
        let reporting = Play::together(&days);
        reporting
            .run(arrange_displays)
            .pack::<Displays>()
            .run(name_unmet)
            .run(note_town);
        let hungry = reports()
            .filter(|(shortfall, _)| shortfall.booth.parameters.market == MarketFlag::Household);
        Play::together(hungry.map(|(_, day)| day)).run(note_food_access);
        let observed =
            reports().filter(|(shortfall, _)| shortfall.staples() == StapleRequests::Observed);
        let refusing = Play::together(observed.map(|(_, day)| day));
        refusing.run(count_turned_away);
        match shortfalls {
            [] => {}
            [Self { booth, .. }, ..] => {
                let device = &booth.world.device;
                let missed = reporting.pool::<Missed>(device);
                let turned_away = refusing.pool::<TurnedAway>(device);
                let first_seller = Self::first_seller(shortfalls);
                let stage = booth.beside([
                    Seller::rows(device, booth.world.config(), first_seller),
                    Self::shortages(device, shortfalls, &missed, &turned_away),
                ]);
                stage
                    .play()
                    .tune(Reporting { first_seller })
                    .hand_over_sums(&missed)
                    .hand_over_sums(&turned_away)
                    .run(report_unmet);
            }
        }
    }

    fn first_seller(shortfalls: &[Self]) -> u32 {
        shortfalls
            .iter()
            .map(|shortfall| shortfall.booth.stall.first_seller)
            .min()
            .unwrap_or_default()
    }

    fn shortages(
        device: &Device,
        shortfalls: &[Self],
        missed: &Pooled<Missed>,
        turned_away: &Pooled<TurnedAway>,
    ) -> TableStore {
        let mut turned_away = turned_away.firsts.iter().copied();
        let shortages = shortfalls
            .iter()
            .zip(&missed.firsts)
            .map(|(shortfall, &missed)| {
                let refused = match shortfall.staples() {
                    StapleRequests::Observed => turned_away.next(),
                    StapleRequests::Unobserved => None,
                };
                (shortfall.booth, missed, refused.unwrap_or(UNOBSERVED))
            })
            .collect::<Vec<_>>();
        TableStore::filled::<Shortage, ShortageMirror, _>(
            device,
            shortages,
            |shortages, row, (booth, missed, turned_away)| {
                shortages.set_good(row, booth.parameters.good);
                shortages.set_first_seller(row, booth.stall.first_seller);
                shortages.set_missed(row, missed);
                shortages.set_turned_away(row, turned_away);
            },
        )
    }

    fn staples(&self) -> StapleRequests {
        staples(
            self.booth.stall.side,
            self.booth.world.config().store_network,
            self.booth.parameters.market,
        )
    }

    fn day(&self) -> Play<'_> {
        let day = self.booth.day();
        day.hand_over::<Lacking>(self.assignment.unmet.clone())
            .hand_over::<Shelves>(self.assignment.shelves.clone())
            .hand_over::<Deals>(self.deals.clone());
        day
    }
}

#[system(over = Seller)]
fn arrange_displays(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    stall: Stall,
    terms: Config<EconomyParameters>,
    shelves: Listed<Shelves>,
    mut displays: Listing<Displays>,
) {
    if shelves.holds(id.row) {
        let seller = stall.first_seller + id.row;
        let market = Marketplace::new(&tables, &config, &profiles);
        let trader = Trader::at(&actors, &firms, seller);
        let good = terms.value.traded_good();
        let stock = Stock::new(&market, &trader, good);
        let handmade = sells_handmade(&profiles, &trader.actor, good);
        if opened(&market, &trader) && (stock.offered || !handmade) {
            let shelf = shelves.at(id.row);
            displays.list(Display {
                seller,
                kind: shelf.kind,
                opened: u32::cast_from(!equal(shelf.amount, zero())),
                quote: stock.quote,
                available: select(stock.offered, stock.available, zero()),
            });
        }
    }
}

#[system(over = Listed<Deals>)]
fn count_turned_away(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    stall: Stall,
    terms: Config<EconomyParameters>,
    shoppers: Shoppers,
    budgets: Budgets,
    deals: Listed<Deals>,
    mut turned_away: Post<TurnedAway>,
) {
    let row = id.row;
    let deals = deals.trades();
    let deal = deals.trade(row);
    let shelf = Stock::new(
        &Marketplace::new(&tables, &config, &profiles),
        &Trader::at(&actors, &firms, deal.offer),
        terms.value.traded_good(),
    );
    if !shelf.offered {
        let mut bought = deal.amount;
        for earlier in deals.first(deal.claim)..row {
            bought = plus(bought, deals.trade(earlier).amount).value;
        }
        let budget = budgets.at(cell_of(&stall, &shoppers, deal.claim).target());
        let wanted = ticks(whole(budget.wanted()), 0);
        let funded = minimum(wanted, divide(budget.opening(), max(shelf.quote, 1)));
        let missed = positive(funded, bought);
        if !equal(missed, zero()) {
            let units = whole(missed);
            turned_away.post(
                deal.offer - stall.first_seller,
                units,
                orders_in(&profiles, comptime!(stall.side), deal.claim, units),
            );
        }
    }
}

#[derive(CubeType)]
struct NamedSeller {
    seller: u32,
    shelf: u32,
    cost: u32,
    compared: u32,
    seen_supply: bool,
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shelf {
    Stocked = 0,
    Bare = 1,
    Unseen = 2,
}
}

#[cube]
impl NamedSeller {
    fn unseen() -> NamedSeller {
        NamedSeller {
            seller: no_actor(),
            shelf: Code::<Shelf>::of(Shelf::Unseen).bits(),
            cost: max_word(),
            compared: 0u32,
            seen_supply: false,
        }
    }

    fn compare(&mut self, seller: u32, shelf: Code<Shelf>, cost: u32) {
        let cheaper = shelf.is(Shelf::Stocked) && cost < self.cost;
        if shelf.bits() < self.shelf || (shelf.bits() == self.shelf && cheaper) {
            self.seller = seller;
            self.shelf = shelf.bits();
            self.cost = cost;
        }
    }

    fn stocked(&self) -> bool {
        Code::<Shelf>::load(self.shelf).is(Shelf::Stocked)
    }

    fn access(&self) -> Code<FoodAccess> {
        let named = Code::select(
            self.stocked(),
            Code::<FoodAccess>::of(FoodAccess::MatchingFailure),
            Code::<FoodAccess>::of(FoodAccess::MissingSupply),
        );
        let unnamed = Code::select(
            self.seen_supply,
            Code::<FoodAccess>::of(FoodAccess::Unaffordable),
            Code::<FoodAccess>::of(FoodAccess::MissingSupply),
        );
        Code::select(self.seller != NO_ACTOR, named, unnamed)
    }
}

#[derive(CubeType)]
struct Visitor {
    buyer: u32,
    at: Location,
    purse: Ticks,
}

#[cube]
fn look(
    display: &Display,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    buying: &BuyerTerms,
    visitor: &Visitor,
    named: &mut NamedSeller,
) {
    let offered = !equal(display.available, zero());
    let trip = visitor
        .at
        .distance(&profiles.at(Ref::new(display.seller)).location());
    if display.seller != visitor.buyer && trip <= config.search_radius {
        named.seen_supply = named.seen_supply || offered;
        let cost = display.quote + ceildiv(trip, config.shipment_speed) * buying.rate;
        if display.quote > 0
            && (buying.access >> display.kind) & 1 == 1
            && cost <= buying.limit
            && !lt(visitor.purse, ticks(cost, 0))
        {
            let shelf = Code::select(
                offered,
                Code::<Shelf>::of(Shelf::Stocked),
                Code::<Shelf>::of(Shelf::Bare),
            );
            named.compared += display.opened;
            named.compare(display.seller, shelf, cost);
        }
    }
}

#[cube]
fn browse(
    displays: &Packed<Displays>,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    buying: &BuyerTerms,
    visitor: &Visitor,
    rotation: u32,
    #[comptime] compared: u32,
) -> NamedSeller {
    let mut named = NamedSeller::unseen();
    let length = displays.count();
    let start =
        mix(profiles.at(Ref::new(visitor.buyer)).sequence() ^ mix(rotation)) % max(length, 1);
    let window = min(length, comptime!(SHELF_WINDOW));
    let mut step = 0u32;
    while step < window && named.compared < compared {
        let display = displays.at((start + step) % max(length, 1));
        look(&display, config, profiles, buying, visitor, &mut named);
        step += 1;
    }
    named
}

#[cube]
fn visited(deals: &TradeRows, buyer: u32, seller: u32) -> bool {
    let mut visited = false;
    let mut row = deals.first(buyer);
    while deals.holds(row, buyer) {
        visited = visited || deals.trade(row).offer == seller;
        row += 1;
    }
    visited
}

#[cube]
fn seekers(
    config: &EconomyConfig,
    crew: &Crew,
    actors: &Actors,
    baskets: &Baskets,
    row: u32,
) -> u32 {
    match comptime!(crew.stall.side) {
        Buyers::Firms => crew.members(row),
        Buyers::Shoppers => {
            let errand = At::<Errand>::new(crew.stall.errand);
            let mut seeking = 0u32;
            for seat in crew.first(row)..crew.past(row) {
                let shopper = actors.at(Ref::new(crew.nth(seat)));
                let wanted = baskets.at(Ref::<Basket>::new(seat)).wanted(errand);
                seeking += min(wanted, households::consumers(config, &shopper));
            }
            seeking
        }
    }
}

#[system(over = Listed<Lacking>)]
fn name_unmet(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    crew: Crew,
    shoppers: Shoppers,
    baskets: Baskets,
    budgets: Budgets,
    terms: Config<EconomyParameters>,
    lacking: Listed<Lacking>,
    displays: Packed<Displays>,
    deals: Listed<Deals>,
    tables: MarketTables,
    towns: HomeTowns,
    mut missed: Post<Missed>,
    mut unserved: Post<Unserved>,
    mut trips: Listing<Trips>,
) {
    let lacking = lacking.at(id.row);
    let wanted = lacking.amount;
    let purse = lacking.budget;
    if !equal(wanted, zero()) && !equal(purse, zero()) {
        let buyer = crew.leader(lacking.owner);
        let trader = Trader::at(&actors, &firms, buyer);
        let mut buying = BuyerTerms::new(
            &config,
            &profiles,
            &trader,
            &terms.value,
            comptime!(crew.stall.side),
            &mut control.words,
        );
        let owner = crew.stall.first_buyer + lacking.owner;
        let budget = budgets.at(cell_of(&crew.stall, &shoppers, owner).target());
        buying.limit = min(buying.limit, budget.limit());
        let visitor = Visitor {
            buyer,
            at: profiles.at(Ref::beside(trader.actor.id())).location(),
            purse,
        };
        let named = browse(
            &displays,
            &config,
            &profiles,
            &buying,
            &visitor,
            terms.value.market_lot,
            comptime!(compared_shops(crew.stall.side, terms.value.market)),
        );
        if comptime!(terms.value.market == MarketFlag::Household) {
            trips.list(Trip {
                shopper: lacking.owner,
                access: named.access().bits(),
            });
        }
        let affordable = minimum(wanted, divide(purse, max(named.cost, 1)));
        let mut counted = false;
        if comptime!(
            staples(crew.stall.side, config.store_network, terms.value.market)
                == StapleRequests::Observed
        ) {
            let shopper = crew.stall.first_buyer + lacking.owner;
            counted = visited(&deals.trades(), shopper, named.seller);
        }
        if named.seller != NO_ACTOR && !equal(affordable, zero()) && !counted {
            missed.post(
                named.seller - crew.stall.first_seller,
                whole(affordable),
                orders_in(
                    &profiles,
                    comptime!(crew.stall.side),
                    buyer,
                    whole(affordable),
                ),
            );
        }
        if !named.stocked() {
            let price = tables.opening_price(terms.value.traded_good() - 1);
            let missing = minimum(wanted, divide(purse, max(price, 1)));
            if !equal(missing, zero()) {
                let seeking = seekers(&config, &crew, &actors, &baskets, lacking.owner);
                unserved.post(
                    towns.of(visitor.at),
                    whole(missing),
                    min(seeking, whole(missing)),
                );
            }
        }
    }
}

#[system(over = Settlement)]
fn note_town(
    id: RowId,
    terms: Config<EconomyParameters>,
    unserved: Sums<Unserved>,
    homes: HomeTowns,
    markets: LocalMarkets,
) {
    let market = homes.market(id.row, terms.value.traded_good());
    let mut market = markets.claim(Unique::<LocalMarket>::assume(market));
    market.add_seekers(unserved.second(id.row));
    market.add_unserved(ticks(unserved.first(id.row), 0));
}

#[system(over = Listed<Trips>)]
fn note_food_access(id: RowId, actors: Actors, crew: Crew, baskets: Baskets, trips: Listed<Trips>) {
    if trips.holds(id.row) {
        let trip = trips.at(id.row);
        let errand = At::<Errand>::new(crew.stall.errand);
        for seat in crew.first(trip.shopper)..crew.past(trip.shopper) {
            if baskets.at(Ref::<Basket>::new(seat)).wanted(errand) > 0 {
                let buyer = Ref::<Actor>::new(crew.nth(seat));
                let mut buyer = actors.claim(Unique::<Actor>::assume(buyer));
                buyer.set_food_access(ticks(trip.access, 0));
            }
        }
    }
}

#[parameters]
struct Reporting {
    first_seller: u32,
}

#[system(over = Seller)]
fn report_unmet(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    reporting: Reporting,
    shortages: Shortages,
    missed: Sums<Missed>,
    turned_away: Sums<TurnedAway>,
    mut refusals: Refusals,
    mut control: Control,
) {
    let seller = reporting.first_seller + id.row;
    let seat = Unique::<Actor>::assume(Ref::<Actor>::new(seller));
    let mut claimed = actors.claim(seat);
    let mut retail = firms.claim_of(seat);
    for row in 0..shortages.count() {
        let shortage = shortages.at(Ref::<Shortage>::new(row));
        if seller >= shortage.first_seller() {
            let shelf = seller - shortage.first_seller();
            let refused = shortage.turned_away();
            let sideline = sells_on_the_side(&profiles, &claimed.view(), shortage.good());
            turn_away(
                &refusals,
                seller,
                select(sideline, 0u32, missed.first(shortage.missed() + shelf)),
                select(sideline, 0u32, missed.second(shortage.missed() + shelf)),
            );
            if refused != comptime!(UNOBSERVED) && !sideline {
                turn_away(
                    &refusals,
                    seller,
                    turned_away.first(refused + shelf),
                    turned_away.second(refused + shelf),
                );
            }
            distribution::record(
                &config,
                &profiles,
                &refusals,
                &mut claimed,
                &mut retail,
                shortage.good(),
                &mut control.words,
            );
        }
    }
}
